"""Юнит-тесты Contradiction Agent backend/agents/contradiction_agent.py (§3.3).

Без сети и без БД: search_chunks и get_llm_client подменяются monkeypatch.
Проверяется пороговая логика (≥0.85 → проверка, <0.85 → пропуск), офлайн-режим
(нет клиента → mode "unverified"), LLM-вердикт (парсинг JSON → conflict),
graceful degrade при сбое LLM и парсинг грязного JSON.
"""

import pytest

from agents import contradiction_agent
from agents.contradiction_agent import (
    _parse_verdict,
    detect_contradictions,
)


def _hit(*, chunk_id, doc_id, similarity, text="фрагмент"):
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "text": text,
        "distance": 1.0 - similarity,
        "similarity": similarity,
        "period_start": None,
        "period_end": None,
    }


def _patch_hits(monkeypatch, hits):
    async def fake_search_chunks(conn, query, *, k=5, period_from=None, period_to=None):
        return list(hits)

    monkeypatch.setattr(contradiction_agent, "search_chunks", fake_search_chunks)


class _StubClient:
    def __init__(self, raw):
        self._raw = raw

    def complete(self, *, system, user, max_tokens=256, temperature=0.0):
        return self._raw


# ---------------------------------------------------------------------------
# Парсинг вердикта
# ---------------------------------------------------------------------------
def test_parse_clean_json():
    v = _parse_verdict('{"conflict": true, "type": "дата", "explanation": "разные годы"}')
    assert v["conflict"] is True
    assert v["type"] == "дата"


def test_parse_dirty_json_with_wrapper():
    raw = 'Вот ответ: {"conflict": false, "type": "", "explanation": "ок"} — конец'
    v = _parse_verdict(raw)
    assert v["conflict"] is False


def test_parse_invalid_json_returns_none():
    v = _parse_verdict("это не json вовсе")
    assert v["conflict"] is None


# ---------------------------------------------------------------------------
# Пороговая логика: ниже 0.85 → нет кандидатов
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_below_high_threshold_skipped(monkeypatch):
    _patch_hits(monkeypatch, [_hit(chunk_id=1, doc_id=10, similarity=0.80)])
    # клиент не должен понадобиться
    monkeypatch.setattr(contradiction_agent, "get_llm_client", lambda: _StubClient("{}"))

    result = await detect_contradictions(None, "новое утверждение")
    assert result == []


# ---------------------------------------------------------------------------
# Офлайн (нет клиента): высокая similarity → unverified, не падаем
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_offline_unverified(monkeypatch):
    _patch_hits(monkeypatch, [_hit(chunk_id=1, doc_id=10, similarity=0.91)])
    monkeypatch.setattr(contradiction_agent, "get_llm_client", lambda: None)

    result = await detect_contradictions(None, "новое утверждение")
    assert len(result) == 1
    assert result[0]["mode"] == "unverified"
    assert result[0]["conflict"] is None
    assert result[0]["conflict_type"] == "unverified"


# ---------------------------------------------------------------------------
# LLM подтверждает конфликт
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_llm_detects_conflict(monkeypatch):
    _patch_hits(monkeypatch, [_hit(chunk_id=2, doc_id=11, similarity=0.90)])
    raw = '{"conflict": true, "type": "численность", "explanation": "разные цифры"}'
    monkeypatch.setattr(contradiction_agent, "get_llm_client", lambda: _StubClient(raw))

    result = await detect_contradictions(None, "утверждение")
    assert len(result) == 1
    assert result[0]["mode"] == "llm"
    assert result[0]["conflict"] is True
    assert result[0]["conflict_type"] == "численность"


# ---------------------------------------------------------------------------
# exclude_doc_id исключает чанки своего документа
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_exclude_doc_id(monkeypatch):
    hits = [
        _hit(chunk_id=1, doc_id=10, similarity=0.90),
        _hit(chunk_id=2, doc_id=20, similarity=0.92),
    ]
    _patch_hits(monkeypatch, hits)
    monkeypatch.setattr(contradiction_agent, "get_llm_client", lambda: None)

    result = await detect_contradictions(None, "текст", exclude_doc_id=10)
    doc_ids = {r["doc_id"] for r in result}
    assert doc_ids == {20}


# ---------------------------------------------------------------------------
# Сбой LLM → graceful unverified
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_llm_failure_graceful(monkeypatch):
    _patch_hits(monkeypatch, [_hit(chunk_id=3, doc_id=12, similarity=0.95)])

    class _Boom:
        def complete(self, **kwargs):
            raise RuntimeError("сеть упала")

    monkeypatch.setattr(contradiction_agent, "get_llm_client", lambda: _Boom())

    result = await detect_contradictions(None, "текст")
    assert result[0]["mode"] == "unverified"
    assert result[0]["conflict"] is None


# ---------------------------------------------------------------------------
# Пустой текст → ValueError
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_empty_text_raises(monkeypatch):
    with pytest.raises(ValueError):
        await detect_contradictions(None, "   ")

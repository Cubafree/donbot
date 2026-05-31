"""Юнит-тесты Search Agent backend/agents/search_agent.py (Этап 2, §4.1).

Без сети и без БД. `search_chunks` подменяется monkeypatch фиктивными hits;
`ANTHROPIC_API_KEY` снят (monkeypatch.delenv) → детерминированная extractive-ветка.

Тесты написаны ПРОТИВ контракта §1 дизайна (STAGE2_DESIGN.md), а не против
реализации: проверяются 6 обязательных ключей результата (answer, citations,
confidence, used_chunks, refused, mode), анти-галлюцинация (отказ при пустом
retrieval/ниже порога), формат citations (только relevant), confidence=top
similarity, порог из env и graceful degrade при сбое LLM.
"""

import pytest

from agents import search_agent
from agents.search_agent import answer_question

# Дословный текст отказа (контракт §1.4).
REFUSAL_TEXT = "недостаточно данных в архиве"


def _hit(*, chunk_id: int, doc_id: int, similarity: float, text: str = "фрагмент"):
    """Собрать фиктивный hit в формате search_chunks (см. retrieval.py)."""
    distance = 1.0 - similarity
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "text": text,
        "distance": distance,
        "similarity": similarity,
        "period_start": None,
        "period_end": None,
    }


def _patch_hits(monkeypatch, hits):
    """Подменить agents.search_agent.search_chunks асинхронным стабом → hits."""

    async def fake_search_chunks(conn, query, *, k=5, period_from=None, period_to=None):
        return list(hits)

    monkeypatch.setattr(search_agent, "search_chunks", fake_search_chunks)


@pytest.fixture
def no_anthropic_key(monkeypatch):
    """Снять ANTHROPIC_API_KEY → _get_synthesizer вернёт None (extractive)."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return None


@pytest.fixture
def default_threshold(monkeypatch):
    """Зафиксировать порог 0.2 (дефолт §1.3) на время теста.

    Порог может читаться через os.getenv в момент вызова ИЛИ быть константой
    уровня модуля SIMILARITY_THRESHOLD. Подстраховываемся с обеих сторон:
    выставляем env и (если атрибут существует) сам модульный атрибут.
    """
    monkeypatch.setenv("ASK_SIMILARITY_THRESHOLD", "0.2")
    if hasattr(search_agent, "SIMILARITY_THRESHOLD"):
        monkeypatch.setattr(search_agent, "SIMILARITY_THRESHOLD", 0.2)
    return 0.2


CITATION_KEYS = {"doc_id", "chunk_id", "similarity"}
RESULT_KEYS = {"answer", "citations", "confidence", "used_chunks", "refused", "mode"}


# ---------------------------------------------------------------------------
# Кейс 1 — refuse_on_empty
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_refuse_on_empty(monkeypatch, no_anthropic_key, default_threshold):
    """Пустой retrieval → честный отказ со всеми полями отказа."""
    _patch_hits(monkeypatch, [])

    result = await answer_question(None, "казачьи станицы на Дону")

    assert result["refused"] is True
    assert result["answer"] == REFUSAL_TEXT
    assert result["citations"] == []
    assert result["confidence"] == 0.0
    assert result["used_chunks"] == 0


# ---------------------------------------------------------------------------
# Кейс 2 — refuse_below_threshold
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_refuse_below_threshold(monkeypatch, no_anthropic_key, default_threshold):
    """Все hits ниже порога 0.2 → отказ (ни один не подтверждает ответ)."""
    hits = [
        _hit(chunk_id=1, doc_id=10, similarity=0.19),
        _hit(chunk_id=2, doc_id=11, similarity=0.05),
    ]
    _patch_hits(monkeypatch, hits)

    result = await answer_question(None, "нерелевантный запрос")

    assert result["refused"] is True
    assert result["answer"] == REFUSAL_TEXT
    assert result["citations"] == []
    assert result["confidence"] == 0.0
    assert result["used_chunks"] == 0


# ---------------------------------------------------------------------------
# Кейс 3 — extractive_answer
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_extractive_answer(monkeypatch, no_anthropic_key, default_threshold):
    """Hits выше порога без ключа → extractive-ответ с корректными citations."""
    hits = [
        _hit(chunk_id=1, doc_id=10, similarity=0.44, text="казачьи станицы у переправ"),
        _hit(chunk_id=2, doc_id=11, similarity=0.31, text="донские броды и перевозы"),
    ]
    _patch_hits(monkeypatch, hits)

    result = await answer_question(None, "казачьи станицы")

    assert result["refused"] is False
    assert result["mode"] == "extractive"
    # Ответ содержит текст топ-чанка (extractive конкатенирует фрагменты).
    assert "казачьи станицы у переправ" in result["answer"]
    # citations ровно по числу прошедших порог hits.
    assert len(result["citations"]) == 2
    assert result["used_chunks"] == 2
    # Каждый citation строго трёхключевой словарь.
    for cit in result["citations"]:
        assert set(cit.keys()) == CITATION_KEYS
    # 6 обязательных ключей результата присутствуют.
    assert RESULT_KEYS <= set(result.keys())


# ---------------------------------------------------------------------------
# Кейс 4 — citations_match_relevant
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_citations_match_relevant(monkeypatch, no_anthropic_key, default_threshold):
    """Смесь выше/ниже порога → в citations только прошедшие порог."""
    hits = [
        _hit(chunk_id=1, doc_id=10, similarity=0.44),  # проходит
        _hit(chunk_id=2, doc_id=11, similarity=0.25),  # проходит
        _hit(chunk_id=3, doc_id=12, similarity=0.10),  # отсекается
        _hit(chunk_id=4, doc_id=13, similarity=0.05),  # отсекается
    ]
    _patch_hits(monkeypatch, hits)

    result = await answer_question(None, "запрос")

    assert result["refused"] is False
    assert result["used_chunks"] == 2
    assert len(result["citations"]) == 2
    cited_chunk_ids = {c["chunk_id"] for c in result["citations"]}
    # Только chunk_id прошедших порог попали в citations.
    assert cited_chunk_ids == {1, 2}
    # Значения citations отражают исходные hits.
    by_chunk = {c["chunk_id"]: c for c in result["citations"]}
    assert by_chunk[1]["doc_id"] == 10
    assert by_chunk[1]["similarity"] == pytest.approx(0.44)
    assert by_chunk[2]["doc_id"] == 11


# ---------------------------------------------------------------------------
# Кейс 5 — confidence_equals_top_similarity
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_confidence_equals_top_similarity(
    monkeypatch, no_anthropic_key, default_threshold
):
    """confidence == max(similarity среди прошедших порог), клампится в [0,1]."""
    hits = [
        _hit(chunk_id=1, doc_id=10, similarity=0.62),
        _hit(chunk_id=2, doc_id=11, similarity=0.41),
        _hit(chunk_id=3, doc_id=12, similarity=0.25),
    ]
    _patch_hits(monkeypatch, hits)

    result = await answer_question(None, "запрос")

    assert result["confidence"] == pytest.approx(0.62)
    assert 0.0 <= result["confidence"] <= 1.0


# ---------------------------------------------------------------------------
# Кейс 6 — threshold_from_env
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_threshold_from_env(monkeypatch, no_anthropic_key):
    """Поднятый ASK_SIMILARITY_THRESHOLD отсекает ранее проходившие hits.

    Порог читается из env (§1.3). Для устойчивости к обоим стилям чтения
    (os.getenv в момент вызова или модульная константа) выставляем env и
    одновременно (если атрибут есть) сам модульный SIMILARITY_THRESHOLD.
    """
    hits = [
        _hit(chunk_id=1, doc_id=10, similarity=0.44),
        _hit(chunk_id=2, doc_id=11, similarity=0.31),
    ]
    _patch_hits(monkeypatch, hits)

    # Низкий порог 0.2 → оба проходят.
    monkeypatch.setenv("ASK_SIMILARITY_THRESHOLD", "0.2")
    if hasattr(search_agent, "SIMILARITY_THRESHOLD"):
        monkeypatch.setattr(search_agent, "SIMILARITY_THRESHOLD", 0.2)
    low = await answer_question(None, "запрос")
    assert low["refused"] is False
    assert low["used_chunks"] == 2

    # Высокий порог 0.5 → оба отсекаются → отказ.
    monkeypatch.setenv("ASK_SIMILARITY_THRESHOLD", "0.5")
    if hasattr(search_agent, "SIMILARITY_THRESHOLD"):
        monkeypatch.setattr(search_agent, "SIMILARITY_THRESHOLD", 0.5)
    high = await answer_question(None, "запрос")
    assert high["refused"] is True
    assert high["citations"] == []


# ---------------------------------------------------------------------------
# Кейс 7 — empty_question_raises
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_empty_question_raises(monkeypatch, no_anthropic_key, default_threshold):
    """Пробельный вопрос → ValueError (валидация на границе, §1.2)."""
    _patch_hits(monkeypatch, [_hit(chunk_id=1, doc_id=10, similarity=0.44)])

    with pytest.raises(ValueError):
        await answer_question(None, "  ")


# ---------------------------------------------------------------------------
# Кейс 8 — llm_failure_degrades_to_extractive
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_llm_failure_degrades_to_extractive(
    monkeypatch, default_threshold
):
    """Падающий синтезатор → graceful degrade в extractive, не 500.

    Подменяем _get_synthesizer на фабрику, возвращающую стаб, чей synthesize
    кидает Exception. Агент должен поймать сбой и вернуть extractive-ответ
    (mode=="extractive", refused==False), а не пробросить исключение.
    """

    class _FailingSynthesizer:
        # synthesize синхронный (§1.5: SDK блокирующий, оборачивается в
        # asyncio.to_thread). Кидаем сразу при вызове — сбой проявится
        # независимо от того, вызывает агент метод напрямую или через to_thread.
        def synthesize(self, question, chunks):
            raise RuntimeError("LLM провайдер недоступен")

    monkeypatch.setattr(search_agent, "_get_synthesizer", lambda: _FailingSynthesizer())

    hits = [_hit(chunk_id=1, doc_id=10, similarity=0.44, text="казачьи станицы")]
    _patch_hits(monkeypatch, hits)

    result = await answer_question(None, "казачьи станицы")

    assert result["refused"] is False
    assert result["mode"] == "extractive"
    # Ответ всё равно содержательный (фрагмент попал в выжимку).
    assert "казачьи станицы" in result["answer"]

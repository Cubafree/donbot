"""Юнит-тесты Search Agent backend/agents/search_agent.py (Этап 2, §3.3).

Веб-обнаружение источников БЕЗ реальной сети: провайдеры (_tavily_search,
_yandex_search) подменяются monkeypatch. Проверяется офлайн-graceful (нет
ключей → []), объединение RU+EN, дедуп по URL (макс. score), сортировка по
score desc, обрезка до max_results, валидация темы/пустого ввода.
"""

import pytest

from agents import search_agent
from agents.search_agent import discover_all, discover_sources


def _res(url, score, source, *, title="t", query="q"):
    return {"url": url, "title": title, "score": score, "source": source, "query": query}


@pytest.fixture
def no_keys(monkeypatch):
    """Снять все ключи провайдеров → офлайн-режим."""
    for k in ("TAVILY_API_KEY", "YANDEX_XML_USER", "YANDEX_XML_KEY"):
        monkeypatch.delenv(k, raising=False)
    return None


# ---------------------------------------------------------------------------
# Офлайн: без ключей оба провайдера дают [] → пустой результат, без падения
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_offline_returns_empty(no_keys):
    result = await discover_sources("cossacks")
    assert result == []


# ---------------------------------------------------------------------------
# Неизвестная тема → ValueError
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_unknown_theme_raises(no_keys):
    with pytest.raises(ValueError):
        await discover_sources("atlantis")


# ---------------------------------------------------------------------------
# Пустая тема → ValueError
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_empty_theme_raises(no_keys):
    with pytest.raises(ValueError):
        await discover_sources("   ")


# ---------------------------------------------------------------------------
# Объединение RU+EN, дедуп по URL (берётся максимальный score), сортировка
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_merge_dedup_and_sort(monkeypatch):
    def fake_yandex(query, *, max_results):
        return [_res("http://a", 0.5, "yandex"), _res("http://dup", 0.4, "yandex")]

    def fake_tavily(query, *, max_results):
        return [_res("http://b", 0.9, "tavily"), _res("http://dup", 0.95, "tavily")]

    monkeypatch.setattr(search_agent, "_yandex_search", fake_yandex)
    monkeypatch.setattr(search_agent, "_tavily_search", fake_tavily)

    result = await discover_sources("cossacks", max_results=10)

    urls = [r["url"] for r in result]
    # Дедуп: http://dup присутствует ровно один раз.
    assert urls.count("http://dup") == 1
    # Дедуп берёт максимальный score (0.95 из tavily, не 0.4 из yandex).
    dup = next(r for r in result if r["url"] == "http://dup")
    assert dup["score"] == pytest.approx(0.95)
    assert dup["source"] == "tavily"
    # Сортировка по score desc: dup(0.95) > b(0.9) > a(0.5).
    assert urls == ["http://dup", "http://b", "http://a"]
    # theme проставлена.
    assert all(r["theme"] == "cossacks" for r in result)


# ---------------------------------------------------------------------------
# Обрезка до max_results
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_truncate_max_results(monkeypatch):
    def fake_tavily(query, *, max_results):
        return [_res(f"http://u{i}", 0.9 - i * 0.1, "tavily") for i in range(5)]

    monkeypatch.setattr(search_agent, "_yandex_search", lambda q, *, max_results: [])
    monkeypatch.setattr(search_agent, "_tavily_search", fake_tavily)

    result = await discover_sources("cossacks", max_results=2)
    assert len(result) == 2
    assert [r["url"] for r in result] == ["http://u0", "http://u1"]


# ---------------------------------------------------------------------------
# discover_all обходит все темы
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_discover_all_covers_themes(monkeypatch):
    monkeypatch.setattr(search_agent, "_yandex_search", lambda q, *, max_results: [])
    monkeypatch.setattr(search_agent, "_tavily_search", lambda q, *, max_results: [])

    result = await discover_all()
    assert set(result.keys()) == set(search_agent.THEME_QUERIES)
    assert all(v == [] for v in result.values())

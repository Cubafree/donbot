"""Юнит-тесты ES-клиента карт backend/ingest/map_index.py (Этап 3, §9.3).

httpx МОКАЕТСЯ (httpx.MockTransport) — без реального Elasticsearch. Проверяется:
идемпотентность создания индекса (400 resource_already_exists → True),
построение fuzzy-DSL поиска и парсинг hits, graceful-деградация при
недоступности ES (ConnectError → False/[]/0 без проброса). Кейсы 11–13 из §9.3.
"""

import json

import httpx
import pytest

from ingest import map_index
from ingest.map_index import (
    ensure_index,
    index_map_toponyms,
    search_maps_by_toponym,
)


# ---------------------------------------------------------------------------
# Хелперы: MockTransport-обёртки httpx (без сети)
# ---------------------------------------------------------------------------
def _client_with_handler(handler):
    """AsyncClient поверх MockTransport с заданным обработчиком запросов."""
    transport = httpx.MockTransport(handler)
    return httpx.AsyncClient(transport=transport, base_url="http://es:9200")


def _patch_asyncclient(monkeypatch, handler):
    """Подменить httpx.AsyncClient в модуле map_index на MockTransport-клиент.

    search_maps_by_toponym/index_map_toponyms создают клиент внутри, поэтому
    перехватываем конструктор и игнорируем переданные kwargs (кроме transport).
    """
    # Захватываем НАСТОЯЩИЙ класс до monkeypatch — иначе _factory звал бы сам
    # себя (map_index.httpx — тот же модуль httpx) и уходил в рекурсию.
    real_async_client = httpx.AsyncClient

    def _factory(*args, **kwargs):
        kwargs.pop("transport", None)
        kwargs.setdefault("base_url", "http://es:9200")
        return real_async_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(map_index.httpx, "AsyncClient", _factory)


# ---------------------------------------------------------------------------
# Кейс 11 — ensure_index идемпотентен (resource_already_exists → True)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ensure_index_idempotent():
    """PUT индекса вернул 400 resource_already_exists → ensure_index == True."""
    def handler(request: httpx.Request) -> httpx.Response:
        # ES отвечает 400 если индекс уже есть — это НЕ ошибка для нас.
        return httpx.Response(
            400,
            json={
                "error": {
                    "type": "resource_already_exists_exception",
                    "reason": "index [map_toponyms/...] already exists",
                },
                "status": 400,
            },
        )

    async with _client_with_handler(handler) as client:
        ok = await ensure_index(client)
    assert ok is True


@pytest.mark.asyncio
async def test_ensure_index_created():
    """PUT индекса вернул 200 (создан) → ensure_index == True."""
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "PUT"
        # Маппинг §5.1 уходит телом запроса.
        body = json.loads(request.content)
        assert "mappings" in body
        return httpx.Response(200, json={"acknowledged": True})

    async with _client_with_handler(handler) as client:
        ok = await ensure_index(client)
    assert ok is True


# ---------------------------------------------------------------------------
# Кейс 12 — search строит fuzzy-DSL и парсит hits
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_search_builds_fuzzy_dsl(monkeypatch):
    """search_maps_by_toponym шлёт match.name.fuzziness и парсит hits в список dict."""
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        # Ответ ES в формате _search.
        return httpx.Response(
            200,
            json={
                "hits": {
                    "total": {"value": 1},
                    "hits": [
                        {
                            "_score": 8.5,
                            "_source": {
                                "name": "Черкасскъ",
                                "map_id": 12,
                                "source_map_id": 12,
                                "year": 1871,
                                "kind": "settlement",
                                "lon": 39.7203,
                                "lat": 47.2357,
                            },
                        }
                    ],
                }
            },
        )

    _patch_asyncclient(monkeypatch, handler)

    results = await search_maps_by_toponym("Черкасскъ", k=5)

    # DSL: match по name с fuzziness.
    match = captured["body"]["query"]["match"]["name"]
    assert match["query"] == "Черкасскъ"
    assert "fuzziness" in match
    # size прокинут из k.
    assert captured["body"].get("size") == 5

    # hits распарсены в [{map_id,...,score}].
    assert len(results) == 1
    hit = results[0]
    assert hit["map_id"] == 12
    assert hit["name"] == "Черкасскъ"
    assert hit["year"] == 1871
    assert hit["score"] == pytest.approx(8.5)


# ---------------------------------------------------------------------------
# Кейс 13 — graceful деградация при недоступности ES
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_es_unavailable_graceful(monkeypatch):
    """ConnectError → ensure_index→False, search→[], index→0 (без проброса)."""
    def handler(request: httpx.Request) -> httpx.Response:
        # MockTransport-обработчик имитирует недоступный кластер.
        raise httpx.ConnectError("ES недоступен", request=request)

    _patch_asyncclient(monkeypatch, handler)

    # ensure_index: при недоступности — False.
    async with _client_with_handler(handler) as client:
        assert await ensure_index(client) is False

    # search: пустой список, без исключения.
    assert await search_maps_by_toponym("Черкасскъ") == []

    # index: backend читает map_toponyms из БД ПЕРЕД bulk в ES, поэтому даём
    # фейковый conn с одной строкой; ES при bulk недоступен → 0 (graceful skip).
    class _FakeConn:
        async def fetch(self, *args, **kwargs):
            return [
                {
                    "toponym_id": 1, "name": "Черкасскъ", "lon": None,
                    "lat": None, "kind": "settlement", "confidence": 0.5,
                    "year": 1871, "source_id": None,
                }
            ]

    indexed = await index_map_toponyms(_FakeConn(), 1)
    assert indexed == 0

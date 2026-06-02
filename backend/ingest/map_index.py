"""Индексация и поиск топонимов карт в Elasticsearch (Этап 3).

Клиент на httpx (пакет elasticsearch НЕ добавляем — нужны лишь create-index +
_bulk + _search, это 3 HTTP-запроса; проект придерживается stdlib/httpx-
минимализма, ср. web-search на urllib).

ES опционален точно как остальные провайдеры: при недоступности
ensure_index→False, index_map_toponyms→0, search_maps_by_toponym→[] (graceful
degrade, лог, без проброса исключения). Юнит-тесты мокают httpx.
"""

import json
import logging
import os

import asyncpg
import httpx

logger = logging.getLogger("map_index")

# Имя ES-индекса топонимов карт (переопределяется env).
MAP_TOPONYMS_INDEX = os.getenv("ES_MAP_INDEX", "map_toponyms")

# Дефолтный URL кластера (как в backend/main.py).
_DEFAULT_ES_URL = os.getenv("ELASTICSEARCH_URL", "http://elasticsearch:9200")

# Маппинг индекса (§5.1): fuzzy-поиск по топониму, русский анализатор,
# geo_point для гео-запросов Этапа 4.
_INDEX_MAPPING = {
    "mappings": {
        "properties": {
            "name": {
                "type": "text",
                "analyzer": "russian",
                "fields": {"raw": {"type": "keyword"}},
            },
            "map_id": {"type": "long"},
            "source_map_id": {"type": "long"},
            "year": {"type": "integer"},
            "kind": {"type": "keyword"},
            "lon": {"type": "float"},
            "lat": {"type": "float"},
            "location": {"type": "geo_point"},
            "confidence": {"type": "float"},
        }
    }
}


def _base_url(base_url: str | None) -> str:
    """Базовый URL ES: явный аргумент или env (как main.py)."""
    return (base_url or _DEFAULT_ES_URL).rstrip("/")


async def ensure_index(
    client: httpx.AsyncClient,
    *,
    base_url: str | None = None,
) -> bool:
    """Создать индекс MAP_TOPONYMS_INDEX с маппингом §5.1, если его нет.

    PUT /{index}; resource_already_exists_exception (HTTP 400) → True
    (idempotent). ES недоступен → False (graceful, лог), НЕ исключение.
    """
    url = f"{_base_url(base_url)}/{MAP_TOPONYMS_INDEX}"
    try:
        resp = await client.put(url, json=_INDEX_MAPPING)
        if resp.status_code in (200, 201):
            return True
        # Индекс уже есть — это успех (идемпотентность).
        if resp.status_code == 400:
            body = _safe_json(resp)
            err_type = (
                body.get("error", {}).get("type")
                if isinstance(body, dict)
                else None
            )
            if err_type == "resource_already_exists_exception":
                return True
        logger.warning(
            "ensure_index неожиданный статус %s: %s",
            resp.status_code,
            resp.text[:200],
        )
        return False
    except httpx.HTTPError as exc:
        logger.warning("ensure_index: ES недоступен (%s)", exc)
        return False


async def index_map_toponyms(
    conn: asyncpg.Connection,
    map_id: int,
    *,
    base_url: str | None = None,
) -> int:
    """Прочитать map_toponyms карты из БД и bulk-проиндексировать в ES.

    _bulk API (NDJSON). _id документа = f"{map_id}:{toponym_id}" (идемпотентность
    переиндексации). location (geo_point) — только при наличии lon/lat.
    Возвращает число проиндексированных. ES недоступен → 0 (graceful skip).
    """
    rows = await conn.fetch(
        """
        SELECT mt.id AS toponym_id, mt.name, mt.lon, mt.lat, mt.kind,
               mt.confidence, m.year, m.source_id
        FROM map_toponyms mt
        JOIN maps m ON m.id = mt.map_id
        WHERE mt.map_id = $1
        ORDER BY mt.id
        """,
        map_id,
    )
    if not rows:
        return 0

    lines: list[str] = []
    for row in rows:
        doc_id = f"{map_id}:{row['toponym_id']}"
        action = {"index": {"_index": MAP_TOPONYMS_INDEX, "_id": doc_id}}
        doc: dict = {
            "name": row["name"],
            "map_id": map_id,
            "source_map_id": row["source_id"],
            "year": row["year"],
            "kind": row["kind"],
            "lon": row["lon"],
            "lat": row["lat"],
            "confidence": row["confidence"],
        }
        # geo_point только при полной привязке (формат {lon, lat}).
        if row["lon"] is not None and row["lat"] is not None:
            doc["location"] = {"lon": row["lon"], "lat": row["lat"]}
        lines.append(json.dumps(action, ensure_ascii=False))
        lines.append(json.dumps(doc, ensure_ascii=False))

    # NDJSON: каждая строка + завершающий перевод строки (требование _bulk).
    payload = "\n".join(lines) + "\n"
    url = f"{_base_url(base_url)}/_bulk?refresh=true"
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            # Индекс должен существовать с нужным маппингом.
            await ensure_index(client, base_url=base_url)
            resp = await client.post(
                url,
                content=payload.encode("utf-8"),
                headers={"Content-Type": "application/x-ndjson"},
            )
            resp.raise_for_status()
            body = _safe_json(resp)
            if isinstance(body, dict) and body.get("errors"):
                # Часть документов могла не проиндексироваться — считаем успешные.
                items = body.get("items", [])
                ok = sum(
                    1
                    for it in items
                    if isinstance(it, dict)
                    and it.get("index", {}).get("status", 500) < 300
                )
                logger.warning("index_map_toponyms: частичные ошибки bulk")
                return ok
            return len(rows)
    except httpx.HTTPError as exc:
        logger.warning("index_map_toponyms: ES недоступен (%s)", exc)
        return 0


async def search_maps_by_toponym(
    query: str,
    *,
    k: int = 10,
    fuzziness: str = "AUTO",
    base_url: str | None = None,
) -> list[dict]:
    """Fuzzy-поиск карт по топониму.

    DSL: match.name с fuzziness (покрывает орфографию: Черкасскъ/Черкасск),
    size=k. Возвращает [{map_id, source_map_id, name, year, kind, lon, lat,
    score}] по score desc. ES недоступен → [] (graceful).
    """
    dsl = {
        "size": k,
        "query": {
            "match": {"name": {"query": query, "fuzziness": fuzziness}}
        },
    }
    url = f"{_base_url(base_url)}/{MAP_TOPONYMS_INDEX}/_search"
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(url, json=dsl)
            resp.raise_for_status()
            body = _safe_json(resp)
    except httpx.HTTPError as exc:
        logger.warning("search_maps_by_toponym: ES недоступен (%s)", exc)
        return []

    if not isinstance(body, dict):
        return []
    hits = body.get("hits", {}).get("hits", [])
    results: list[dict] = []
    for hit in hits:
        src = hit.get("_source", {}) if isinstance(hit, dict) else {}
        results.append(
            {
                "map_id": src.get("map_id"),
                "source_map_id": src.get("source_map_id"),
                "name": src.get("name"),
                "year": src.get("year"),
                "kind": src.get("kind"),
                "lon": src.get("lon"),
                "lat": src.get("lat"),
                "score": hit.get("_score") if isinstance(hit, dict) else None,
            }
        )
    return results


def _safe_json(resp: httpx.Response):
    """Распарсить JSON ответа ES; None при невалидном теле."""
    try:
        return resp.json()
    except (ValueError, json.JSONDecodeError):
        return None

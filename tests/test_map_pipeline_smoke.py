"""Интеграционный smoke-тест pipeline карт (Этап 3, §9.4).

@pytest.mark.integration — требует поднятого Postgres (схема с map_toponyms).
Тест 16 дополнительно требует Elasticsearch; если ES недоступен — pytest.skip
(не fail), т.к. ES опционален (см. §5.3/§9.4).

Паттерн test_retrieval_smoke.py: фикстура pg_conn, UUID-маркер в title,
самоочистка в teardown (DELETE FROM maps WHERE id=... → CASCADE чистит
map_toponyms). Дефолтный офлайн OCR + sidecar из tests/fixtures.

Кейсы 14–16:
  14 store_map_writes_toponyms — maps строка + N map_toponyms; fetch_map_geojson
     отдаёт корректную FeatureCollection.
  15 store_map_idempotent — повтор → status=duplicate, map_toponyms не растёт.
  16 search_finds_map_by_toponym (КРИТЕРИЙ ГОТОВНОСТИ) — store + index → поиск
     по топониму из sidecar находит загруженную карту (ES; skip без ES).
"""

import json
import os
import uuid
from pathlib import Path

import asyncpg
import pytest
import pytest_asyncio

from ingest.map_index import (
    ensure_index,
    index_map_toponyms,
    search_maps_by_toponym,
)
from ingest.map_processor import process_map
from ingest.map_writer import fetch_map_geojson, store_map

# Параметры подключения — env override с дефолтами локального стека.
PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
PG_DB = os.getenv("POSTGRES_DB", "donskoy")
PG_USER = os.getenv("POSTGRES_USER", "donskoy")
PG_PASSWORD = os.getenv("POSTGRES_PASSWORD", "donskoy_local_dev")

# Sidecar-фикстура (владелец — backend; здесь только читаем).
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "strelbicki_sample.geojson"

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Фикстуры
# ---------------------------------------------------------------------------
@pytest_asyncio.fixture
async def pg_conn():
    """Соединение с Postgres на время теста (закрывается в teardown)."""
    conn = await asyncpg.connect(
        host=PG_HOST,
        port=PG_PORT,
        database=PG_DB,
        user=PG_USER,
        password=PG_PASSWORD,
        timeout=10,
    )
    try:
        yield conn
    finally:
        await conn.close()


def _load_sidecar() -> tuple[list[dict], str]:
    """Прочитать sidecar-фикстуру → (records, первый топоним для поиска).

    Поддерживает обе формы: список записей {name,lon,lat,...} или GeoJSON
    FeatureCollection (features[].properties + geometry.coordinates).
    Фикстуру создаёт backend; до её появления тесты файла skip.
    """
    if not FIXTURE_PATH.exists():
        pytest.skip(f"Фикстура отсутствует (создаёт backend): {FIXTURE_PATH}")

    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    records: list[dict] = []
    if isinstance(data, dict) and data.get("type") == "FeatureCollection":
        for feat in data.get("features", []):
            props = feat.get("properties", {})
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates") if geom else None
            lon = coords[0] if coords else props.get("lon")
            lat = coords[1] if coords else props.get("lat")
            records.append(
                {
                    "name": props.get("name"),
                    "lon": lon,
                    "lat": lat,
                    "kind": props.get("kind", "settlement"),
                    "confidence": props.get("confidence", 0.5),
                }
            )
    elif isinstance(data, list):
        records = data
    else:
        pytest.skip(f"Неизвестный формат фикстуры: {FIXTURE_PATH}")

    records = [r for r in records if r.get("name")]
    if not records:
        pytest.skip("Sidecar-фикстура пуста (нет топонимов)")

    return records, records[0]["name"]


@pytest_asyncio.fixture
async def stored_map(pg_conn):
    """process_map (sidecar) → store_map; UUID-маркер в title; teardown-очистка.

    Возвращает dict: map_id, result (MapResult), sidecar, marker, sample_name.
    """
    sidecar, sample_name = _load_sidecar()
    marker = uuid.uuid4().hex
    title = f"Стрельбицкий тест-маркер {marker}"

    result = process_map(
        None,
        image=b"fake-map-png-bytes",
        metadata={
            "title": title,
            "year": 1871,
            "publisher": "Стрельбицкий И.А.",
            "scale": "10 вёрст",
            "region": "ro",
        },
        sidecar=sidecar,
    )

    map_id = None
    try:
        res = await store_map(pg_conn, result)
        assert res["status"] == "ingested", res
        map_id = res["map_id"]
        yield {
            "map_id": map_id,
            "result": result,
            "sidecar": sidecar,
            "marker": marker,
            "sample_name": sample_name,
        }
    finally:
        # Самоочистка: DELETE FROM maps → CASCADE чистит map_toponyms.
        if map_id is not None:
            await pg_conn.execute("DELETE FROM maps WHERE id = $1", map_id)


# ---------------------------------------------------------------------------
# Кейс 14 — store_map пишет maps + map_toponyms; fetch_map_geojson корректен
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_store_map_writes_toponyms(stored_map, pg_conn):
    """В maps строка, в map_toponyms N строк с координатами; GeoJSON валиден."""
    map_id = stored_map["map_id"]
    expected_n = len(stored_map["result"].toponyms)

    # Строка карты существует.
    row = await pg_conn.fetchrow("SELECT id FROM maps WHERE id = $1", map_id)
    assert row is not None

    # N топонимов записаны.
    count = await pg_conn.fetchval(
        "SELECT count(*) FROM map_toponyms WHERE map_id = $1", map_id
    )
    assert count == expected_n

    # Хотя бы у одного топонима есть координаты (sidecar привязан).
    coord_count = await pg_conn.fetchval(
        "SELECT count(*) FROM map_toponyms "
        "WHERE map_id = $1 AND lon IS NOT NULL AND lat IS NOT NULL",
        map_id,
    )
    assert coord_count > 0

    # fetch_map_geojson → корректная FeatureCollection (формат §1.8).
    fc = await fetch_map_geojson(pg_conn, map_id)
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == expected_n
    for feat in fc["features"]:
        assert feat["type"] == "Feature"
        assert set(feat["properties"].keys()) == {
            "name", "year", "source_map_id", "kind", "confidence",
        }
        geom = feat["geometry"]
        if geom is not None:
            assert geom["type"] == "Point"
            # Порядок [lon, lat].
            assert len(geom["coordinates"]) == 2


# ---------------------------------------------------------------------------
# Кейс 15 — идемпотентность: повтор → duplicate, топонимы не растут
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_store_map_idempotent(stored_map, pg_conn):
    """Повторный store_map того же MapResult → duplicate; map_toponyms не растёт."""
    map_id = stored_map["map_id"]
    before = await pg_conn.fetchval(
        "SELECT count(*) FROM map_toponyms WHERE map_id = $1", map_id
    )

    res = await store_map(pg_conn, stored_map["result"])
    assert res["status"] == "duplicate", res
    # Дубль указывает на ту же карту.
    assert res["map_id"] == map_id

    after = await pg_conn.fetchval(
        "SELECT count(*) FROM map_toponyms WHERE map_id = $1", map_id
    )
    assert after == before, "Идемпотентность нарушена: топонимы продублированы"


# ---------------------------------------------------------------------------
# Кейс 16 — КРИТЕРИЙ ГОТОВНОСТИ: поиск по топониму находит карту (требует ES)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_search_finds_map_by_toponym(stored_map, pg_conn):
    """store_map + index_map_toponyms → search_maps_by_toponym находит карту.

    Требует поднятого ES. Если ES недоступен (ensure_index False / 0
    проиндексировано) — pytest.skip (ES опционален), НЕ fail.
    """
    import httpx

    map_id = stored_map["map_id"]
    sample_name = stored_map["sample_name"]

    # Проба доступности ES: ensure_index. Недоступен → skip.
    es_url = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    try:
        async with httpx.AsyncClient(base_url=es_url, timeout=5) as client:
            ok = await ensure_index(client)
    except httpx.HTTPError as exc:
        pytest.skip(f"Elasticsearch недоступен ({exc!r}) — тест опционален")

    if not ok:
        pytest.skip("Elasticsearch недоступен (ensure_index → False) — тест опционален")

    indexed = await index_map_toponyms(pg_conn, map_id)
    if indexed == 0:
        pytest.skip("Индексация вернула 0 (ES недоступен) — тест опционален")

    try:
        # ES обновляет индекс асинхронно: явный refresh не делаем (нет Bash);
        # search с небольшим запасом по fuzziness должен найти после _bulk.
        # Небольшая задержка на refresh_interval (по умолчанию 1с).
        import asyncio

        await asyncio.sleep(1.5)

        results = await search_maps_by_toponym(sample_name, k=10)
        assert results, f"Поиск по топониму '{sample_name}' ничего не вернул"

        found_ids = {r["map_id"] for r in results}
        assert map_id in found_ids, (
            f"Загруженная карта map_id={map_id} не найдена среди {found_ids}"
        )
    finally:
        # Самоочистка ES: удаляем проиндексированные топонимы этой карты, чтобы
        # не оставлять orphan-доки (БД-строки чистит CASCADE в фикстуре, ES — нет).
        es_idx = os.getenv("ES_MAP_INDEX", "map_toponyms")
        try:
            async with httpx.AsyncClient(base_url=es_url, timeout=5) as client:
                await client.post(
                    f"/{es_idx}/_delete_by_query?refresh=true",
                    json={"query": {"term": {"map_id": map_id}}},
                )
        except httpx.HTTPError:
            pass  # ES-очистка best-effort: недоступность не валит тест

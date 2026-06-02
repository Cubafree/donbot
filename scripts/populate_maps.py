"""Идемпотентное наполнение карт (Этап 3).

CLI-скрипт `python scripts/populate_maps.py`: для каждой seed-карты —
process_map (офлайн OCR + sidecar) → store_map → index_map_toponyms.
Зеркалит структуру scripts/populate.py: пул через _pool_kwargs, idempotent,
graceful skip (FileNotFoundError → maps_failed; ES недоступен → indexed += 0).

MVP-режим — локальные seed-файлы (PDF карты + sidecar-GeoJSON топонимов).
SEED_MAPS/MAP_SOURCE_URLS пусты/закомментированы с TODO до появления реальных
данных — скрипт корректно отрабатывает на пустых списках. Дефолтный офлайн OCR
→ бесплатно, LLM/Vision-бюджет цел (как Hash-эмбеддинги в populate_web.py).

Запуск делает Lead (у субагентов нет Bash):
  set -a && . ./.env && set +a
  POSTGRES_HOST=localhost PYTHONPATH=backend .venv-test/bin/python \
      scripts/populate_maps.py
"""

import asyncio
import json
import logging
import os

import asyncpg

from ingest.map_index import index_map_toponyms
from ingest.map_processor import process_map
from ingest.map_writer import store_map

logger = logging.getLogger("populate_maps")

# Seed-карты: локальные PDF + sidecar-GeoJSON топонимов. Реальные данные Lead
# кладёт в data/seed/maps/. До появления данных список пуст (как SEED_PDFS).
SEED_MAPS: list[dict] = [
    # TODO: реальные карты Стрельбицкого 1871. Пример записи:
    # {
    #     "pdf": "data/seed/maps/strelbicki_1871_sheet.pdf",   # PDF карты
    #     "sidecar": "data/seed/maps/strelbicki_1871.geojson",  # топонимы+координаты
    #     "metadata": {
    #         "title": "Карта Стрельбицкого, лист ...",
    #         "year": 1871, "publisher": "Стрельбицкий И.А.",
    #         "scale": "10 вёрст", "region": "ro",
    #         "hint_bbox": [38.0, 46.0, 42.0, 49.0],
    #     },
    # },
]

# Сетевой режим (загрузка карт по URL через crawl/ingest) — позже.
MAP_SOURCE_URLS: list[str] = [
    # TODO: "https://retromap.ru/...", "https://etomesto.ru/..." (сетевой режим)
]


def _pool_kwargs() -> dict:
    """Параметры пула asyncpg из окружения (host по умолчанию localhost)."""
    return dict(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "donskoy"),
        user=os.getenv("POSTGRES_USER", "donskoy"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
        min_size=1,
        max_size=5,
    )


def _load_sidecar(path: str) -> list[dict]:
    """Прочитать sidecar-GeoJSON и вернуть список записей топонимов.

    Ожидается FeatureCollection: features[].properties (name/kind/confidence) +
    geometry.coordinates [lon, lat] при наличии. Возвращает список словарей,
    совместимый с OfflineGeojsonBackend (режим A).
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    records: list[dict] = []
    for feature in data.get("features", []):
        props = feature.get("properties", {}) or {}
        geometry = feature.get("geometry") or {}
        coords = geometry.get("coordinates") if isinstance(geometry, dict) else None
        lon = lat = None
        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            lon, lat = coords[0], coords[1]  # GeoJSON: [lon, lat]
        records.append(
            {
                "name": props.get("name", ""),
                "lon": lon,
                "lat": lat,
                "kind": props.get("kind", "settlement"),
                "confidence": props.get("confidence", 0.5),
            }
        )
    return records


def _bump_map(stats: dict, status: str) -> None:
    """Учесть статус store_map в счётчиках (ingested|duplicate|иное)."""
    if status == "ingested":
        stats["maps_ingested"] += 1
    elif status == "duplicate":
        stats["maps_duplicate"] += 1
    else:
        stats["maps_failed"] += 1


async def populate_maps() -> dict:
    """Загрузить seed-карты: process_map → store_map → index_map_toponyms.

    Idempotent: повтор → store_map отдаёт status=duplicate (phash/метаданные),
    топонимы не растут, переиндексация перезаписывает по стабильному _id ES.
    Корректно отрабатывает на пустом SEED_MAPS (валидный «зелёный» прогон).
    """
    pool = await asyncpg.create_pool(**_pool_kwargs())
    stats = {
        "maps_ingested": 0,
        "maps_duplicate": 0,
        "maps_failed": 0,
        "toponyms": 0,
        "indexed": 0,
    }
    try:
        async with pool.acquire() as conn:
            for entry in SEED_MAPS:
                pdf_path = entry.get("pdf")
                sidecar_path = entry.get("sidecar")
                metadata = entry.get("metadata", {})
                try:
                    content = None
                    if pdf_path:
                        with open(pdf_path, "rb") as f:
                            content = f.read()
                    sidecar = (
                        _load_sidecar(sidecar_path) if sidecar_path else None
                    )

                    # process_map синхронна → в отдельный поток.
                    result = await asyncio.to_thread(
                        process_map,
                        content,
                        metadata=metadata,
                        sidecar=sidecar,
                    )
                    res = await store_map(conn, result)
                    _bump_map(stats, res["status"])
                    stats["toponyms"] += res.get("toponym_count", 0)

                    # Индексация только для свежезагруженных карт.
                    if res["status"] == "ingested":
                        stats["indexed"] += await index_map_toponyms(
                            conn, res["map_id"]
                        )
                except FileNotFoundError as exc:
                    logger.warning("seed map not found, skip: %s", exc)
                    stats["maps_failed"] += 1
                except Exception as exc:  # noqa: BLE001 — изолируем сбой источника
                    logger.error("map ingest failed %s: %s", pdf_path, exc)
                    stats["maps_failed"] += 1

            # Сетевой режим (MAP_SOURCE_URLS) — заглушка до реализации.
            for url in MAP_SOURCE_URLS:
                logger.info("network map source not implemented yet, skip: %s", url)
    finally:
        await pool.close()

    logger.info("populate_maps done: %s", stats)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(populate_maps())

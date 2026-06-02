"""Запись карты в БД (Этап 3).

Отдельный модуль (НЕ в map_processor.py — тот остаётся чистым/testable без БД).
Зеркалит транзакционный стиль _store_document из agents.ingestion_agent:
одна транзакция, idempotent через is_duplicate_map (phash/метаданные).

store_map: MapResult → maps (+ производные settlements/rivers/roads TEXT[] для
обратной совместимости) + map_toponyms (координаты для GeoJSON).
fetch_map_geojson: сборка GeoJSON FeatureCollection карты из map_toponyms.
"""

import asyncpg

from ingest.dedup import is_duplicate_map
from ingest.map_processor import MapResult


def _names_by_kind(result: MapResult, kind: str) -> list[str]:
    """Имена топонимов заданного kind (для производных maps.* TEXT[])."""
    return [t.name for t in result.toponyms if t.kind == kind]


async def store_map(conn: asyncpg.Connection, result: MapResult) -> dict:
    """Записать MapResult в maps + map_toponyms (одна транзакция).

    1. is_duplicate_map(image_hash, year, publisher, scale) → dup_id; если найден
       → {"status":"duplicate","map_id":dup_id,"toponym_count":0} (idempotent).
    2. INSERT maps (с производными rivers/settlements/roads по kind) RETURNING id.
    3. executemany INSERT map_toponyms (map_id, name, lon, lat, kind, confidence).
    4. {"status":"ingested","map_id":id,"toponym_count":N}.
    """
    dup_id = await is_duplicate_map(
        conn,
        image_hash=result.image_hash,
        year=result.year,
        publisher=result.publisher,
        scale=result.scale,
    )
    if dup_id is not None:
        return {"status": "duplicate", "map_id": dup_id, "toponym_count": 0}

    settlements = _names_by_kind(result, "settlement")
    rivers = _names_by_kind(result, "river")
    roads = _names_by_kind(result, "road")

    async with conn.transaction():
        map_id = await conn.fetchval(
            """
            INSERT INTO maps (
                image_hash, title, year, publisher, scale, region,
                description_text, rivers, settlements, roads, source_id
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            RETURNING id
            """,
            result.image_hash,
            result.title,
            result.year,
            result.publisher,
            result.scale,
            result.region,
            result.description_text,
            rivers,
            settlements,
            roads,
            result.source_id,
        )

        toponym_rows = [
            (map_id, t.name, t.lon, t.lat, t.kind, t.confidence)
            for t in result.toponyms
        ]
        if toponym_rows:
            await conn.executemany(
                """
                INSERT INTO map_toponyms (
                    map_id, name, lon, lat, kind, confidence
                )
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                toponym_rows,
            )

    return {
        "status": "ingested",
        "map_id": map_id,
        "toponym_count": len(toponym_rows),
    }


async def fetch_map_geojson(conn: asyncpg.Connection, map_id: int) -> dict:
    """Собрать GeoJSON FeatureCollection карты из map_toponyms.

    Для /maps API Этапа 4 и проверки записи. Формат Feature — §1.8: топоним с
    координатами → Point [lon, lat]; без координат → geometry=None. properties:
    name, year, source_map_id, kind, confidence.
    """
    # year/source_id берём из самой карты (общие для всех её топонимов).
    map_row = await conn.fetchrow(
        "SELECT year, source_id FROM maps WHERE id = $1", map_id
    )
    year = map_row["year"] if map_row else None
    source_map_id = map_row["source_id"] if map_row else None

    rows = await conn.fetch(
        """
        SELECT name, lon, lat, kind, confidence
        FROM map_toponyms
        WHERE map_id = $1
        ORDER BY id
        """,
        map_id,
    )

    features: list[dict] = []
    for row in rows:
        if row["lon"] is not None and row["lat"] is not None:
            geometry: dict | None = {
                "type": "Point",
                "coordinates": [row["lon"], row["lat"]],  # RFC 7946: [lon, lat]
            }
        else:
            geometry = None
        features.append(
            {
                "type": "Feature",
                "geometry": geometry,
                "properties": {
                    "name": row["name"],
                    "year": year,
                    "source_map_id": source_map_id,
                    "kind": row["kind"],
                    "confidence": row["confidence"],
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}

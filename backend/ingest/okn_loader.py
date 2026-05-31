"""Загрузчик справочника поселений ОКН (Этап 1).

ОКН — объекты культурного наследия. parse_okn() маппит сырые записи в поля
known_settlements; load_settlements() выполняет идемпотентный full-refresh:
удаляет все ранее загруженные ОКН-записи (по source_ids LIKE 'okn:%') и
вставляет новые в одной транзакции.

РИСК: формат источника okn.donland.ru не подтверждён. Endpoint/путь НЕ
хардкодится — передаётся вызывающей стороной. parse_okn ожидает уже
распарсенный список словарей (raw) и устойчив к отсутствию координат.
"""

import asyncpg

# Уверенность по умолчанию для записей ОКН.
_OKN_CONFIDENCE = 0.7
# Префикс мягкой ссылки на источник ОКН.
_OKN_SOURCE_PREFIX = "okn:"


def _first(record: dict, *keys, default=None):
    """Вернуть первое непустое значение по списку альтернативных ключей."""
    for key in keys:
        if key in record and record[key] not in (None, ""):
            return record[key]
    return default


def _to_float(value) -> float | None:
    """Привести значение к float; None при невозможности."""
    if value is None or value == "":
        return None
    try:
        return float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return None


def _to_int(value) -> int | None:
    """Привести значение к int; None при невозможности."""
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_okn(raw) -> list[dict]:
    """Преобразовать сырые записи ОКН в записи known_settlements.

    raw — итерируемое словарей произвольного (но правдоподобного) формата.
    Строки без обеих координат (lat/lon) пропускаются. Регион берётся из
    записи для формирования source_ids=['okn:<reg>'].

    Возвращает список словарей с ключами: name, lat, lon, culture,
    settlement_type, period_start, period_end, source_ids, confidence.
    """
    parsed: list[dict] = []
    for record in raw or []:
        if not isinstance(record, dict):
            continue

        lat = _to_float(_first(record, "lat", "latitude", "y"))
        lon = _to_float(_first(record, "lon", "lng", "longitude", "x"))
        # Без координат запись не пригодна для геосправочника.
        if lat is None or lon is None:
            continue

        name = _first(record, "name", "title", "object_name", default="")
        region = _first(record, "region", "reg", "region_code", default="ro")
        culture = _first(record, "culture", "people", "ethnos")
        settlement_type = _first(
            record, "settlement_type", "type", "object_type"
        )
        period_start = _to_int(
            _first(record, "period_start", "year_from", "date_from")
        )
        period_end = _to_int(
            _first(record, "period_end", "year_to", "date_to")
        )

        parsed.append(
            {
                "name": name,
                "lat": lat,
                "lon": lon,
                "culture": culture,
                "settlement_type": settlement_type,
                "period_start": period_start,
                "period_end": period_end,
                "source_ids": [f"{_OKN_SOURCE_PREFIX}{region}"],
                "confidence": _OKN_CONFIDENCE,
            }
        )
    return parsed


async def load_settlements(conn: asyncpg.Connection, records: list[dict]) -> int:
    """Идемпотентно загрузить записи ОКН в known_settlements (full-refresh).

    В одной транзакции: удаляются все строки, у которых хотя бы один элемент
    source_ids начинается с 'okn:', затем bulk INSERT новых записей. Возвращает
    число вставленных строк.

    records — результат parse_okn() (уже отфильтрованный по координатам).
    """
    async with conn.transaction():
        # Удаляем ранее загруженные ОКН-записи: source_ids — TEXT[], проверяем
        # наличие элемента с префиксом 'okn:' через подзапрос с unnest.
        await conn.execute(
            """
            DELETE FROM known_settlements
            WHERE EXISTS (
                SELECT 1 FROM unnest(source_ids) AS sid
                WHERE sid LIKE 'okn:%'
            )
            """
        )

        if not records:
            return 0

        rows = [
            (
                r["name"],
                r["lat"],
                r["lon"],
                r.get("period_start"),
                r.get("period_end"),
                r.get("culture"),
                r.get("settlement_type"),
                r.get("source_ids", []),
                r.get("confidence", _OKN_CONFIDENCE),
            )
            for r in records
        ]

        await conn.executemany(
            """
            INSERT INTO known_settlements (
                name, lat, lon, period_start, period_end,
                culture, settlement_type, source_ids, confidence
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """,
            rows,
        )

    return len(rows)

"""Интеграционный smoke-тест наполнения known_settlements (Этап 2, §4.3).

@pytest.mark.integration — требует поднятого Postgres (localhost:5432) со схемой.
Запуск только юнитов исключает файл: pytest -m "not integration".

Покрывает загрузку ОКН из фикстуры tests/fixtures/okn_sample.json через
parse_okn/load_settlements (стабильный контракт Этапа 1) и идемпотентность
(full-refresh по source_ids LIKE 'okn:%'). scripts.populate (NEW, пишется
параллельно) импортируется опционально: при отсутствии тест по нему скипается,
не ломая прогон.

Самоочистка teardown: DELETE FROM known_settlements по маркеру 'okn:%' (тот же
механизм, что использует load_settlements при full-refresh).
"""

import json
import os
import uuid

import asyncpg
import pytest
import pytest_asyncio

from ingest.okn_loader import load_settlements, parse_okn

PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
PG_DB = os.getenv("POSTGRES_DB", "donskoy")
PG_USER = os.getenv("POSTGRES_USER", "donskoy")
PG_PASSWORD = os.getenv("POSTGRES_PASSWORD", "donskoy_local_dev")

# Путь к фикстуре ОКН от корня репозитория (tests/ → ../).
FIXTURE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tests",
    "fixtures",
    "okn_sample.json",
)

# Запрос числа okn-строк (маркер source_ids с префиксом 'okn:').
_COUNT_OKN_SQL = """
SELECT count(*) FROM known_settlements
WHERE EXISTS (
    SELECT 1 FROM unnest(source_ids) AS sid WHERE sid LIKE 'okn:%'
)
"""

pytestmark = pytest.mark.integration


@pytest_asyncio.fixture
async def pg_conn():
    """Соединение с Postgres; teardown чистит okn-строки known_settlements."""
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
        # Самоочистка: убираем все ОКН-записи (маркер 'okn:%'), чтобы тест не
        # оставлял следов в общей таблице known_settlements.
        await conn.execute(
            """
            DELETE FROM known_settlements
            WHERE EXISTS (
                SELECT 1 FROM unnest(source_ids) AS sid WHERE sid LIKE 'okn:%'
            )
            """
        )
        await conn.close()


def _load_fixture() -> list[dict]:
    """Прочитать сырые записи ОКН из фикстуры."""
    with open(FIXTURE_PATH, encoding="utf-8") as f:
        return json.load(f)


async def _count_okn(conn) -> int:
    """Число okn-строк в known_settlements."""
    return await conn.fetchval(_COUNT_OKN_SQL)


# ---------------------------------------------------------------------------
# Кейс 12 — populate_loads_settlements
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_populate_loads_settlements(pg_conn):
    """Загрузка ОКН: появляются okn-записи; запись без координат отфильтрована.

    Фикстура содержит 7 записей, одна — «Запись без координат» (без lat/lon).
    parse_okn обязан её отбросить → load_settlements вставляет ровно 6 строк.
    """
    raw = _load_fixture()
    records = parse_okn(raw)

    # parse_okn отфильтровал запись без координат (7 → 6).
    assert len(records) == 6, f"Ожидалось 6 валидных записей, получено {len(records)}"
    assert all("lat" in r and "lon" in r for r in records)
    # «Запись без координат» не попала в результат.
    names = {r["name"] for r in records}
    assert "Запись без координат" not in names
    # Все записи помечены source_ids с префиксом 'okn:'.
    assert all(
        any(sid.startswith("okn:") for sid in r["source_ids"]) for r in records
    )

    inserted = await load_settlements(pg_conn, records)
    assert inserted == 6

    # В таблице видны okn-строки с маркером 'okn:ro'.
    in_db = await _count_okn(pg_conn)
    assert in_db == 6

    row = await pg_conn.fetchrow(
        """
        SELECT name, source_ids FROM known_settlements
        WHERE EXISTS (
            SELECT 1 FROM unnest(source_ids) AS sid WHERE sid = 'okn:ro'
        )
        LIMIT 1
        """
    )
    assert row is not None
    assert "okn:ro" in list(row["source_ids"])


# ---------------------------------------------------------------------------
# Кейс 13 — populate_idempotent
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_populate_idempotent(pg_conn):
    """Повторная загрузка ОКН (full-refresh) → одинаковое число okn-строк."""
    records = parse_okn(_load_fixture())

    first = await load_settlements(pg_conn, records)
    count_after_first = await _count_okn(pg_conn)

    second = await load_settlements(pg_conn, records)
    count_after_second = await _count_okn(pg_conn)

    # full-refresh: оба прогона вставляют одинаковое число строк.
    assert first == second == 6
    # Дубли не накапливаются — счётчик стабилен между прогонами.
    assert count_after_first == count_after_second == 6


# ---------------------------------------------------------------------------
# Кейс 12/13 через scripts.populate (опционально, если файл уже написан)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_populate_script_idempotent(pg_conn, monkeypatch):
    """scripts.populate.populate() идемпотентен по числу okn-строк.

    scripts/populate.py — NEW (пишется параллельно). Если модуль/функция ещё
    не готовы — skip, чтобы не валить прогон. Скрипт сам открывает пул, поэтому
    направляем его на тот же Postgres через env и указываем фикстуру ОКН.
    """
    populate = pytest.importorskip("scripts.populate").populate

    # Направляем скрипт на тестовый Postgres и фикстуру.
    monkeypatch.setenv("POSTGRES_HOST", PG_HOST)
    monkeypatch.setenv("POSTGRES_PORT", str(PG_PORT))
    monkeypatch.setenv("POSTGRES_DB", PG_DB)
    monkeypatch.setenv("POSTGRES_USER", PG_USER)
    monkeypatch.setenv("POSTGRES_PASSWORD", PG_PASSWORD)
    monkeypatch.setenv("OKN_FIXTURE", FIXTURE_PATH)
    # Без ключей провайдеров — офлайн-безопасный прогон.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    stats_first = await populate()
    count_first = await _count_okn(pg_conn)

    stats_second = await populate()
    count_second = await _count_okn(pg_conn)

    # ОКН full-refresh → стабильное число okn-строк (6 валидных из фикстуры).
    assert count_first == count_second == 6
    # Скрипт сообщает число загруженных settlements.
    assert stats_first["settlements"] == stats_second["settlements"] == 6

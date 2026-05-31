"""Интеграционные тесты схемы PostgreSQL + pgvector «Донской Архивариус» (Этап 0).

Требует поднятого стека (docker compose up): Postgres доступен и схема
из scripts/init.sql применена. Запуск только юнит-тестов исключает этот файл:
pytest -m "not integration".

Параметры подключения берутся из окружения (POSTGRES_*) с дефолтами для
локального стека (localhost:5432, donskoy/donskoy/donskoy_local_dev).
"""

import os

import asyncpg
import pytest
import pytest_asyncio

# Параметры подключения — env override с дефолтами локального стека.
PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
PG_DB = os.getenv("POSTGRES_DB", "donskoy")
PG_USER = os.getenv("POSTGRES_USER", "donskoy")
PG_PASSWORD = os.getenv("POSTGRES_PASSWORD", "donskoy_local_dev")

# Ожидаемые объекты схемы (раздел 3.2 / scripts/init.sql).
EXPECTED_TABLES = {
    "documents",
    "chunks",
    "maps",
    "known_settlements",
    "seen_documents",
}
EXPECTED_INDEX = "idx_chunks_embedding"

pytestmark = pytest.mark.integration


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


@pytest.mark.asyncio
async def test_vector_extension_available(pg_conn):
    """Расширение vector (pgvector) установлено в БД."""
    exists = await pg_conn.fetchval(
        "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
    )
    assert exists == 1, "Расширение pgvector не установлено"


@pytest.mark.asyncio
async def test_all_tables_exist(pg_conn):
    """Все 5 таблиц из раздела 3.2 присутствуют в схеме public."""
    rows = await pg_conn.fetch(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
        """
    )
    present = {row["table_name"] for row in rows}
    missing = EXPECTED_TABLES - present
    assert not missing, f"Отсутствуют таблицы: {sorted(missing)}"


@pytest.mark.asyncio
@pytest.mark.parametrize("table", sorted(EXPECTED_TABLES))
async def test_table_exists(pg_conn, table):
    """Каждая ожидаемая таблица существует (параметризованно)."""
    exists = await pg_conn.fetchval("SELECT to_regclass($1)", f"public.{table}")
    assert exists is not None, f"Таблица {table} не найдена"


@pytest.mark.asyncio
async def test_hnsw_embedding_index_exists(pg_conn):
    """HNSW-индекс idx_chunks_embedding по chunks.embedding присутствует."""
    row = await pg_conn.fetchrow(
        """
        SELECT indexname, indexdef
        FROM pg_indexes
        WHERE schemaname = 'public'
          AND tablename = 'chunks'
          AND indexname = $1
        """,
        EXPECTED_INDEX,
    )
    assert row is not None, f"Индекс {EXPECTED_INDEX} не найден"
    # Индекс должен быть именно HNSW по столбцу embedding.
    indexdef = row["indexdef"].lower()
    assert "hnsw" in indexdef, "Индекс не использует метод hnsw"
    assert "embedding" in indexdef, "Индекс не покрывает столбец embedding"


@pytest.mark.asyncio
async def test_chunks_embedding_is_vector_1536(pg_conn):
    """Столбец chunks.embedding имеет тип vector размерности 1536."""
    # Тип vector представлен в information_schema как USER-DEFINED;
    # размерность достоверно читаем из format_type атрибута.
    coltype = await pg_conn.fetchval(
        """
        SELECT format_type(a.atttypid, a.atttypmod)
        FROM pg_attribute a
        JOIN pg_class c ON c.oid = a.attrelid
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public'
          AND c.relname = 'chunks'
          AND a.attname = 'embedding'
          AND a.attnum > 0
          AND NOT a.attisdropped
        """
    )
    assert coltype is not None, "Столбец chunks.embedding не найден"
    assert "vector(1536)" in coltype.lower(), (
        f"Ожидался тип vector(1536), получен {coltype}"
    )

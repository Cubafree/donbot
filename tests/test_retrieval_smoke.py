"""Интеграционный smoke-тест retrieval (Этап 1).

@pytest.mark.integration — требует поднятого Postgres (localhost:5432) с
применённой схемой и pgvector. Запуск только юнитов исключает этот файл:
pytest -m "not integration".

Сценарий: ингестируем 2 различных образца текста с уникальными UUID-маркерами
(чтобы doc_fingerprint/url_hash были уникальны и dedup не мешал между прогонами),
затем семантическим поиском по «казачьему» запросу убеждаемся, что топ-результат
относится к казачьему документу и similarity убывает.

Идемпотентность: все вставленные documents удаляются в teardown (ON DELETE
CASCADE уберёт чанки); соответствующие записи seen_documents тоже чистятся.

Без OPENAI_API_KEY используется HashEmbedder (lexical fallback) — для лексически
выраженного контраста запрос-текстов этого достаточно для smoke.
"""

import os
import uuid

import asyncpg
import pytest
import pytest_asyncio

from agents.ingestion_agent import _ingest_text
from ingest.dedup import url_hash
from ingest.retrieval import search_chunks

# Параметры подключения — env override с дефолтами локального стека.
PG_HOST = os.getenv("POSTGRES_HOST", "localhost")
PG_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
PG_DB = os.getenv("POSTGRES_DB", "donskoy")
PG_USER = os.getenv("POSTGRES_USER", "donskoy")
PG_PASSWORD = os.getenv("POSTGRES_PASSWORD", "donskoy_local_dev")

pytestmark = pytest.mark.integration


@pytest_asyncio.fixture
async def pg_conn():
    """Соединение с Postgres на время теста."""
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


@pytest_asyncio.fixture
async def ingested_samples(pg_conn):
    """Ингест 2 контрастных образцов с уникальными маркерами; teardown-очистка.

    Возвращает dict с doc_id казачьего и колонийского документов и общим маркером.
    """
    # Уникальный маркер прогона: гарантирует уникальность doc_fingerprint/url.
    marker = uuid.uuid4().hex

    cossack_text = (
        f"Тест-маркер {marker}. Донские казачьи станицы располагались у речных "
        "переправ через Дон. Казаки несли сторожевую службу на переправах, "
        "станицы росли вдоль донских берегов и охраняли броды и перевозы."
    )
    colony_text = (
        f"Тест-маркер {marker}. Немецкие колонии отличались высоким качеством "
        "обработки почвы. Колонисты вели образцовое земледелие, плодородный "
        "чернозём и аккуратные поля характеризовали немецкие колонии в степи."
    )

    samples = {
        "marker": marker,
        "cossack_url": f"pdf://test-cossack-{marker}",
        "colony_url": f"pdf://test-colony-{marker}",
        "cossack_doc_id": None,
        "colony_doc_id": None,
    }
    inserted_urls: list[str] = []

    try:
        res_cossack = await _ingest_text(
            pg_conn,
            url=samples["cossack_url"],
            text=cossack_text,
            source_type="test",
            source_weight=1.0,
        )
        res_colony = await _ingest_text(
            pg_conn,
            url=samples["colony_url"],
            text=colony_text,
            source_type="test",
            source_weight=1.0,
        )

        # Оба образца должны успешно записаться (уникальные маркеры → не дубли).
        assert res_cossack["status"] == "ingested", res_cossack
        assert res_colony["status"] == "ingested", res_colony

        samples["cossack_doc_id"] = res_cossack["doc_id"]
        samples["colony_doc_id"] = res_colony["doc_id"]
        inserted_urls = [samples["cossack_url"], samples["colony_url"]]

        yield samples
    finally:
        # Самоочистка: удаляем свои documents (CASCADE уберёт чанки) и seen_documents.
        for doc_id in (samples["cossack_doc_id"], samples["colony_doc_id"]):
            if doc_id is not None:
                await pg_conn.execute("DELETE FROM documents WHERE id = $1", doc_id)
        for url in inserted_urls:
            await pg_conn.execute(
                "DELETE FROM seen_documents WHERE url_hash = $1", url_hash(url)
            )


@pytest.mark.asyncio
async def test_cossack_query_returns_cossack_doc_on_top(ingested_samples, pg_conn):
    """Поиск по казачьему запросу возвращает казачий документ первым."""
    results = await search_chunks(
        pg_conn, "казачьи станицы на Дону у переправ", k=3
    )
    assert results, "Поиск не вернул результатов"

    top = results[0]
    # Топ-результат должен относиться к казачьему документу.
    assert top["doc_id"] == ingested_samples["cossack_doc_id"], (
        f"Ожидался казачий doc_id={ingested_samples['cossack_doc_id']}, "
        f"получен {top['doc_id']}"
    )
    # И его текст содержит казачью лексику (доп. проверка по подстроке).
    assert "казач" in top["text"].lower() or "станиц" in top["text"].lower()


@pytest.mark.asyncio
async def test_similarity_is_descending(ingested_samples, pg_conn):
    """similarity результатов монотонно не возрастает (ближайшие первыми)."""
    results = await search_chunks(
        pg_conn, "казачьи станицы на Дону у переправ", k=3
    )
    assert results, "Поиск не вернул результатов"

    sims = [r["similarity"] for r in results]
    # Сортировка по distance asc эквивалентна similarity desc.
    assert sims == sorted(sims, reverse=True), f"similarity не убывает: {sims}"

    # Контракт similarity = 1 - distance.
    for r in results:
        assert r["similarity"] == pytest.approx(1.0 - r["distance"], abs=1e-9)


@pytest.mark.asyncio
async def test_result_schema(ingested_samples, pg_conn):
    """Каждый результат содержит ожидаемые поля."""
    results = await search_chunks(pg_conn, "немецкие колонии и почва", k=3)
    assert results
    required = {
        "chunk_id",
        "doc_id",
        "text",
        "distance",
        "similarity",
        "period_start",
        "period_end",
    }
    for r in results:
        assert required <= set(r.keys()), f"Не хватает полей: {required - set(r.keys())}"

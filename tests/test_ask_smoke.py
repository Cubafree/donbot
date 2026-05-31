"""Интеграционный smoke-тест Search Agent answer_question (Этап 2, §4.2).

@pytest.mark.integration — требует поднятого Postgres (localhost:5432) со схемой
и pgvector. Запуск только юнитов исключает файл: pytest -m "not integration".

Паттерн зеркалит test_retrieval_smoke.py: ингест 2 контрастных образцов
(казачий vs колонийский) с уникальным UUID-маркером и самоочисткой в teardown
(DELETE documents → CASCADE убирает чанки + DELETE seen_documents по url_hash).

Без OPENAI_API_KEY/ANTHROPIC_API_KEY работает Hash-эмбеддер + extractive-ветка
(детерминизм). Проверяем grounded-ответ на релевантный запрос, честный отказ на
нерелевантный и проброс фильтра периода.
"""

import os
import uuid

import asyncpg
import pytest
import pytest_asyncio

from agents.ingestion_agent import _ingest_text
from agents.search_agent import answer_question
from ingest.dedup import url_hash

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
async def no_llm_keys(monkeypatch):
    """Снять ключи провайдеров → Hash + extractive (офлайн-детерминизм)."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ASK_SIMILARITY_THRESHOLD", "0.2")
    return None


@pytest_asyncio.fixture
async def ingested_samples(pg_conn):
    """Ингест 2 контрастных образцов с маркером; самоочистка в teardown.

    Казачий образец датирован 1700-ми годами, колонийский — 1800-ми, чтобы
    тест фильтра периода мог их разделять.
    """
    marker = uuid.uuid4().hex

    cossack_text = (
        f"Тест-маркер {marker}. В 1740 году донские казачьи станицы располагались "
        "у речных переправ через Дон. Казаки несли сторожевую службу на переправах, "
        "станицы росли вдоль донских берегов и охраняли броды и перевозы."
    )
    colony_text = (
        f"Тест-маркер {marker}. В 1840 году немецкие колонии отличались высоким "
        "качеством обработки почвы. Колонисты вели образцовое земледелие, "
        "плодородный чернозём и аккуратные поля характеризовали немецкие колонии."
    )

    samples = {
        "marker": marker,
        "cossack_url": f"pdf://test-ask-cossack-{marker}",
        "colony_url": f"pdf://test-ask-colony-{marker}",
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

        assert res_cossack["status"] == "ingested", res_cossack
        assert res_colony["status"] == "ingested", res_colony

        samples["cossack_doc_id"] = res_cossack["doc_id"]
        samples["colony_doc_id"] = res_colony["doc_id"]
        inserted_urls = [samples["cossack_url"], samples["colony_url"]]

        yield samples
    finally:
        for doc_id in (samples["cossack_doc_id"], samples["colony_doc_id"]):
            if doc_id is not None:
                await pg_conn.execute("DELETE FROM documents WHERE id = $1", doc_id)
        for url in inserted_urls:
            await pg_conn.execute(
                "DELETE FROM seen_documents WHERE url_hash = $1", url_hash(url)
            )


# ---------------------------------------------------------------------------
# Кейс 9 — ask_returns_grounded_answer
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ask_returns_grounded_answer(ingested_samples, pg_conn, no_llm_keys):
    """Релевантный запрос → grounded-ответ с citation на казачий документ."""
    result = await answer_question(pg_conn, "казачьи станицы на Дону у переправ")

    assert result["refused"] is False, result
    assert result["citations"], "Ожидались непустые citations"
    # Хотя бы один citation ссылается на казачий документ.
    cited_docs = {c["doc_id"] for c in result["citations"]}
    assert ingested_samples["cossack_doc_id"] in cited_docs, (
        f"Ожидался citation на казачий doc_id={ingested_samples['cossack_doc_id']}, "
        f"получены {cited_docs}"
    )
    # Ответ содержит казачью лексику (extractive выжимка из топ-чанка).
    answer_low = result["answer"].lower()
    assert "казач" in answer_low or "станиц" in answer_low, result["answer"]
    # confidence в допустимом диапазоне.
    assert 0.0 <= result["confidence"] <= 1.0


# ---------------------------------------------------------------------------
# Кейс 10 — ask_refuses_on_irrelevant
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ask_refuses_on_irrelevant(ingested_samples, pg_conn, no_llm_keys):
    """Запрос с лексикой вне корпуса → честный отказ (Hash-similarity ниже порога)."""
    result = await answer_question(
        pg_conn, "космодром спутник орбита квантовый процессор"
    )

    assert result["refused"] is True, result
    assert result["citations"] == []
    assert result["answer"] == "недостаточно данных в архиве"
    assert result["confidence"] == 0.0
    assert result["used_chunks"] == 0


# ---------------------------------------------------------------------------
# Кейс 11 — ask_period_filter
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ask_period_filter(ingested_samples, pg_conn, no_llm_keys):
    """Период вне дат образцов → отказ либо только чанки внутри периода.

    Образцы датированы 1740/1840. Запрашиваем непересекающийся ранний период
    [1500, 1600]: ни один чанк не попадает → ожидаем либо отказ, либо (если
    что-то вернулось) все citations принадлежат документу с периодом внутри
    запроса. Так проверяется проброс period_from/period_to в search_chunks.
    """
    result = await answer_question(
        pg_conn,
        "казачьи станицы на Дону у переправ",
        period_from=1500,
        period_to=1600,
    )

    if result["refused"]:
        # Ожидаемый исход: вне периода данных нет → отказ.
        assert result["citations"] == []
    else:
        # Если что-то вернулось — фильтр должен был отсечь оба наших образца
        # (1740 и 1840 вне [1500,1600]); наши doc_id не должны фигурировать.
        cited_docs = {c["doc_id"] for c in result["citations"]}
        assert ingested_samples["cossack_doc_id"] not in cited_docs
        assert ingested_samples["colony_doc_id"] not in cited_docs

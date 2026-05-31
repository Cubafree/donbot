"""FastAPI-приложение «Донской Архивариус» (Этап 0–1).

Каркас с health-check'ом и эндпоинтами ingest/search. Пул соединений asyncpg
и эмбеддер-синглтон создаются в lifespan и хранятся в app.state. Параметры
подключения читаются из переменных окружения.
"""

import os
from contextlib import asynccontextmanager

import asyncpg
import httpx
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from agents.ingestion_agent import ingest_pdf, ingest_url
from agents.search_agent import answer_question
from ingest.embedder import get_embedder
from ingest.retrieval import search_chunks

# Конфигурация подключений из окружения (значения по умолчанию — для compose).
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "donskoy")
POSTGRES_USER = os.getenv("POSTGRES_USER", "donskoy")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")
ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://elasticsearch:9200")

# Лимит размера PDF (~50 МБ) для защиты от чрезмерных загрузок.
MAX_PDF_SIZE = 50 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Жизненный цикл приложения: пул соединений и эмбеддер-синглтон."""
    pool = await asyncpg.create_pool(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        database=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
        min_size=1,
        max_size=10,
    )
    app.state.pool = pool
    # Эмбеддер выбирается один раз на старте (OpenAI или lexical fallback).
    app.state.embedder = get_embedder()
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(title="Донской Архивариус API", version="0.2.0", lifespan=lifespan)


# ----------------------------------------------------------------------------
# Pydantic-модели контрактов API.
# ----------------------------------------------------------------------------
class IngestUrlRequest(BaseModel):
    """Тело JSON-запроса web-ingest по URL."""

    url: str = Field(..., min_length=1)
    source_type: str | None = None
    source_weight: float = 1.0


class IngestResponse(BaseModel):
    """Ответ ingest: статус, идентификатор документа, число чанков."""

    status: str
    doc_id: int | None = None
    chunk_count: int = 0


class SearchHit(BaseModel):
    """Один результат семантического поиска."""

    chunk_id: int
    doc_id: int
    text: str
    distance: float
    similarity: float
    period_start: int | None = None
    period_end: int | None = None


class SearchResponse(BaseModel):
    """Ответ поиска: запрос и список результатов."""

    query: str
    results: list[SearchHit]


class AskRequest(BaseModel):
    """Тело JSON-запроса RAG-вопроса к архиву."""

    question: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    period_from: int | None = None
    period_to: int | None = None


class Citation(BaseModel):
    """Ссылка на подтверждающий чанк в ответе."""

    doc_id: int
    chunk_id: int
    similarity: float


class AskResponse(BaseModel):
    """Ответ RAG: текст, ссылки, уверенность, флаг отказа и режим синтеза."""

    answer: str
    citations: list[Citation]
    confidence: float
    used_chunks: int
    refused: bool
    mode: str | None = None  # опционально; диагностика провайдера


async def check_postgres(pool: asyncpg.Pool) -> bool:
    """Проверка соединения с PostgreSQL через пул простым SELECT 1."""
    try:
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        return True
    except Exception:
        return False


async def check_elasticsearch() -> bool:
    """Проверка состояния кластера Elasticsearch (статус не red)."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{ELASTICSEARCH_URL}/_cluster/health")
            resp.raise_for_status()
            status = resp.json().get("status")
            return status in ("green", "yellow")
    except Exception:
        return False


@app.get("/health")
async def health(request: Request):
    """Health-check: статус подключения к Postgres (пул) и Elasticsearch."""
    pg_ok = await check_postgres(request.app.state.pool)
    es_ok = await check_elasticsearch()
    healthy = pg_ok and es_ok

    payload = {
        "status": "ok" if healthy else "degraded",
        "services": {
            "postgres": "up" if pg_ok else "down",
            "elasticsearch": "up" if es_ok else "down",
        },
    }
    return JSONResponse(status_code=200 if healthy else 503, content=payload)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    request: Request,
    url: str | None = Form(default=None),
    source_type: str | None = Form(default=None),
    source_weight: float = Form(default=1.0),
    file: UploadFile | None = File(default=None),
):
    """Загрузка документа: JSON {url,...} ИЛИ multipart с PDF-файлом.

    Поддерживаются два режима:
      - application/json: {"url","source_type","source_weight"} — web-ingest;
      - multipart/form-data: file=<pdf> (+ form source_type/source_weight).
    422 если не передан ни url, ни файл; 503 если web-режим, а crawl4ai не
    установлен; PDF крупнее ~50 МБ отклоняется (413).
    """
    pool: asyncpg.Pool = request.app.state.pool
    content_type = request.headers.get("content-type", "")

    # Режим JSON (web-ingest по URL).
    if content_type.startswith("application/json"):
        body = await request.json()
        payload = IngestUrlRequest(**body)
        async with pool.acquire() as conn:
            try:
                result = await ingest_url(
                    conn,
                    payload.url,
                    source_type=payload.source_type,
                    source_weight=payload.source_weight,
                )
            except RuntimeError as exc:
                # crawl4ai не установлен — web-режим недоступен.
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return IngestResponse(**result)

    # Режим multipart: либо PDF-файл, либо url в форме.
    if file is not None:
        content = await file.read()
        if len(content) > MAX_PDF_SIZE:
            raise HTTPException(status_code=413, detail="PDF превышает лимит 50 МБ")
        async with pool.acquire() as conn:
            result = await ingest_pdf(
                conn,
                content,
                source_url=None,
                source_type=source_type or "pdf",
                source_weight=source_weight,
            )
        return IngestResponse(**result)

    if url:
        async with pool.acquire() as conn:
            try:
                result = await ingest_url(
                    conn,
                    url,
                    source_type=source_type,
                    source_weight=source_weight,
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return IngestResponse(**result)

    # Ни url, ни файла — некорректный запрос.
    raise HTTPException(
        status_code=422, detail="Требуется либо url, либо файл PDF"
    )


@app.get("/search", response_model=SearchResponse)
async def search(
    request: Request,
    q: str = Query(..., min_length=1),
    k: int = Query(default=5, ge=1, le=50),
    period_from: int | None = Query(default=None),
    period_to: int | None = Query(default=None),
):
    """Семантический поиск по чанкам. q обязателен (422 при пустом)."""
    pool: asyncpg.Pool = request.app.state.pool
    async with pool.acquire() as conn:
        hits = await search_chunks(
            conn,
            q,
            k=k,
            period_from=period_from,
            period_to=period_to,
        )
    return SearchResponse(query=q, results=[SearchHit(**h) for h in hits])


@app.post("/ask", response_model=AskResponse)
async def ask(request: Request, body: AskRequest):
    """RAG-ответ строго по архиву. Пустой вопрос → 422 (Pydantic).

    Отказ Search Agent — это валидный 200 с refused=True, НЕ 4xx/5xx. Сбой
    LLM деградирует в extractive внутри агента, поэтому 5xx эндпоинт не отдаёт
    (кроме отказа пула/БД).
    """
    pool: asyncpg.Pool = request.app.state.pool
    async with pool.acquire() as conn:
        result = await answer_question(
            conn,
            body.question,
            k=body.k,
            period_from=body.period_from,
            period_to=body.period_to,
        )
    return AskResponse(**result)

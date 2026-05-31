"""Ingestion-агент (Этап 1).

Пайплайн загрузки документа в БД:
  fetch контент → проверка дубля (is_duplicate) → чанкинг → эмбеддинг →
  транзакционная запись (documents → chunks → chunk_count → seen_documents).

Источники: web (Crawl4AI, ленивый импорт) и PDF (PyMuPDF). Импорт модуля и
PDF-путь работают без установленного crawl4ai.

Формат вектора: register_vector (pgvector.asyncpg) — embedding передаётся как
numpy-массив, тип регистрируется на соединении.
"""

import hashlib

import asyncpg
import numpy as np
from pgvector.asyncpg import register_vector

from ingest.chunker import chunk_text
from ingest.dedup import (
    content_simhash,
    doc_fingerprint,
    is_duplicate,
    url_hash,
)
from ingest.embedder import get_embedder

# Синтетическая схема для PDF без исходного URL.
_PDF_URL_SCHEME = "pdf://"


def _pdf_synthetic_url(content: bytes) -> str:
    """Синтетический ключ для PDF без URL: pdf://sha256(content)."""
    return f"{_PDF_URL_SCHEME}{hashlib.sha256(content).hexdigest()}"


def extract_pdf_text(content: bytes) -> str:
    """Извлечь текст из PDF-байтов через PyMuPDF (конкатенация страниц)."""
    import fitz  # PyMuPDF; обязательная зависимость Этапа 1

    parts: list[str] = []
    with fitz.open(stream=content, filetype="pdf") as doc:
        for page in doc:
            parts.append(page.get_text())
    return "\n\n".join(parts)


async def fetch_url(url: str) -> str:
    """Загрузить и извлечь текст веб-страницы через Crawl4AI.

    Импорт crawl4ai выполняется лениво: при отсутствии пакета поднимается
    RuntimeError, чтобы web-режим деградировал явно, не ломая импорт модуля
    и PDF-путь.
    """
    try:
        from crawl4ai import AsyncWebCrawler  # ленивый импорт
    except ImportError as exc:  # пакет опционален
        raise RuntimeError("crawl4ai not installed") from exc

    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(url=url)
        # Предпочитаем markdown, иначе очищенный текст/HTML.
        return (
            getattr(result, "markdown", None)
            or getattr(result, "cleaned_html", None)
            or getattr(result, "text", "")
            or ""
        )


async def _store_document(
    conn: asyncpg.Connection,
    *,
    url: str,
    text: str,
    source_type: str | None,
    source_weight: float,
    chunks: list[dict],
    embeddings: list[list[float]],
) -> dict:
    """Транзакционная запись документа и его чанков.

    Возвращает {"status","doc_id","chunk_count"}. UniqueViolationError
    (гонка по url_hash/doc_fingerprint) трактуется как duplicate.
    """
    u_hash = url_hash(url)
    fp = doc_fingerprint(text)
    simhash = content_simhash(text)

    # register_vector — единый формат передачи вектора в asyncpg.
    await register_vector(conn)

    try:
        async with conn.transaction():
            doc_id = await conn.fetchval(
                """
                INSERT INTO documents (
                    url_hash, doc_fingerprint, source_type, source_weight
                )
                VALUES ($1, $2, $3, $4)
                RETURNING id
                """,
                u_hash,
                fp,
                source_type,
                source_weight,
            )

            # Пакетная вставка чанков с денормализованным source_weight.
            chunk_rows = [
                (
                    doc_id,
                    chunk["text"],
                    np.asarray(embedding, dtype=np.float32),
                    chunk["period_start"],
                    chunk["period_end"],
                    chunk["confidence_score"],
                    chunk["location_mentions"],
                    chunk["culture_mentions"],
                    source_weight,
                )
                for chunk, embedding in zip(chunks, embeddings)
            ]
            await conn.executemany(
                """
                INSERT INTO chunks (
                    doc_id, text, embedding, period_start, period_end,
                    confidence_score, location_mentions, culture_mentions,
                    source_weight
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                """,
                chunk_rows,
            )

            n = len(chunk_rows)
            await conn.execute(
                "UPDATE documents SET chunk_count = $1 WHERE id = $2",
                n,
                doc_id,
            )

            # Журнал дедупликации.
            await conn.execute(
                """
                INSERT INTO seen_documents (
                    url_hash, doc_fingerprint, content_simhash,
                    source_type, chunk_count
                )
                VALUES ($1, $2, $3, $4, $5)
                ON CONFLICT (url_hash) DO NOTHING
                """,
                u_hash,
                fp,
                simhash,
                source_type,
                n,
            )
    except asyncpg.UniqueViolationError:
        # Гонка вставки: документ уже загружен параллельно — это дубль.
        return {"status": "duplicate", "doc_id": None, "chunk_count": 0}

    return {"status": "ingested", "doc_id": doc_id, "chunk_count": n}


async def _ingest_text(
    conn: asyncpg.Connection,
    *,
    url: str,
    text: str,
    source_type: str | None,
    source_weight: float,
) -> dict:
    """Общая часть пайплайна для уже извлечённого текста."""
    if await is_duplicate(conn, url, text):
        return {"status": "duplicate", "doc_id": None, "chunk_count": 0}

    chunks = chunk_text(text)
    if not chunks:
        return {"status": "empty", "doc_id": None, "chunk_count": 0}

    embedder = get_embedder()
    embeddings = embedder.embed_batch([c["text"] for c in chunks])

    return await _store_document(
        conn,
        url=url,
        text=text,
        source_type=source_type,
        source_weight=source_weight,
        chunks=chunks,
        embeddings=embeddings,
    )


async def ingest_url(
    conn: asyncpg.Connection,
    url: str,
    *,
    source_type: str | None = None,
    source_weight: float = 1.0,
) -> dict:
    """Загрузить веб-документ по URL в БД.

    Возвращает {"status": "ingested|duplicate|empty", "doc_id": int|None,
    "chunk_count": int}. Поднимает RuntimeError, если crawl4ai не установлен.
    """
    text = await fetch_url(url)
    return await _ingest_text(
        conn,
        url=url,
        text=text,
        source_type=source_type,
        source_weight=source_weight,
    )


async def ingest_pdf(
    conn: asyncpg.Connection,
    content: bytes,
    *,
    source_url: str | None = None,
    source_type: str = "pdf",
    source_weight: float = 1.0,
) -> dict:
    """Загрузить PDF (байты) в БД.

    Если source_url не задан, формируется синтетический ключ pdf://sha256.
    Возвращает {"status","doc_id","chunk_count"}.
    """
    text = extract_pdf_text(content)
    url = source_url or _pdf_synthetic_url(content)
    return await _ingest_text(
        conn,
        url=url,
        text=text,
        source_type=source_type,
        source_weight=source_weight,
    )

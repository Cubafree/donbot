"""Семантический поиск по чанкам (Этап 1).

Эмбеддит запрос тем же get_embedder(), что и ingest, и ищет ближайшие чанки
по косинусному расстоянию через HNSW-индекс pgvector.

Формат вектора: register_vector (pgvector.asyncpg) — параметр запроса
передаётся как numpy/list, регистрация типа выполняется на соединении.
"""

import asyncpg
import numpy as np
from pgvector.asyncpg import register_vector

from ingest.embedder import get_embedder

# Параметр точности HNSW при поиске (компромисс recall/латентность).
HNSW_EF_SEARCH = 40


async def search_chunks(
    conn: asyncpg.Connection,
    query: str,
    *,
    k: int = 5,
    period_from: int | None = None,
    period_to: int | None = None,
) -> list[dict]:
    """Найти k ближайших чанков к запросу с опциональным фильтром периода.

    Возвращает список словарей: chunk_id, doc_id, text, distance, similarity,
    period_start, period_end. similarity = 1 - distance (косинусное расстояние).

    Фильтр периода применяется ПОСТ-ФИЛЬТРОМ в Python после ANN-поиска: HNSW
    возвращает топ-K по вектору без учёта периода, поэтому при включённом
    фильтре мы берём с запасом (k * 4) кандидатов из индекса и отсекаем
    несовпадающие по периоду уже в коде. Это компромисс Этапа 1; точная
    фильтрация на уровне SQL отложена (требует pre-filter/partial-index).
    """
    embedder = get_embedder()
    query_vector = np.asarray(embedder.embed_text(query), dtype=np.float32)

    # При активном фильтре периода берём расширенный кандидатный набор.
    period_filter = period_from is not None or period_to is not None
    fetch_k = k * 4 if period_filter else k

    # register_vector — единый формат передачи вектора в asyncpg.
    await register_vector(conn)

    async with conn.transaction():
        # SET LOCAL действует только в пределах текущей транзакции.
        await conn.execute(f"SET LOCAL hnsw.ef_search = {HNSW_EF_SEARCH}")
        rows = await conn.fetch(
            """
            SELECT
                id           AS chunk_id,
                doc_id,
                text,
                period_start,
                period_end,
                embedding <=> $1 AS distance
            FROM chunks
            ORDER BY embedding <=> $1
            LIMIT $2
            """,
            query_vector,
            fetch_k,
        )

    results: list[dict] = []
    for row in rows:
        ps = row["period_start"]
        pe = row["period_end"]
        # Пост-фильтр периода: чанк проходит, если его интервал пересекается
        # с запрошенным [period_from, period_to]. Чанки без периода (None)
        # при активном фильтре отбрасываются.
        if period_filter:
            if ps is None and pe is None:
                continue
            lo = ps if ps is not None else pe
            hi = pe if pe is not None else ps
            if period_from is not None and hi < period_from:
                continue
            if period_to is not None and lo > period_to:
                continue

        distance = float(row["distance"])
        results.append(
            {
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "text": row["text"],
                "distance": distance,
                "similarity": 1.0 - distance,
                "period_start": ps,
                "period_end": pe,
            }
        )
        if len(results) >= k:
            break

    return results

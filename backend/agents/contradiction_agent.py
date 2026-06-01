"""Contradiction Agent (Этап 2, спек §3.3) — поиск противоречий между чанками.

При добавлении нового текста ищет семантически близкие существующие чанки и
проверяет, не противоречат ли они новому утверждению:
  - similarity ≥ HIGH (0.85) → LLM-проверка конфликта (та же тема, разные факты);
  - similarity < LOW (0.7) → пропустить (экономия ~80% вызовов LLM);
  - офлайн (нет LLM-провайдера) → конфликт не подтверждаем, помечаем "unverified".

LLM-вердикт берётся через общий llm.client (OpenRouter → Anthropic → None).
record_contradiction() опционально фиксирует найденный конфликт в БД
(chunks.conflicts_with / conflict_type / resolution). Без сети возвращает
детерминированный «unverified» — тестируется офлайн.
"""

import asyncio
import json
import logging
import os

import asyncpg

from ingest.retrieval import search_chunks
from llm.client import get_llm_client

logger = logging.getLogger(__name__)

# Пороги similarity (спек §3.3).
HIGH_THRESHOLD = float(os.getenv("CONTRADICTION_HIGH", "0.85"))
LOW_THRESHOLD = float(os.getenv("CONTRADICTION_LOW", "0.7"))

# System-промпт LLM-проверки конфликта. Требуем строгий JSON для парсинга.
_SYSTEM_PROMPT = (
    "Ты — историк-аналитик. Тебе даны два фрагмента об одной теме (донские "
    "поселения 1500–1900). Определи, ПРОТИВОРЕЧАТ ли они друг другу по фактам "
    "(даты, места, численность, принадлежность). Различие в формулировках без "
    "фактического конфликта — НЕ противоречие. Ответь СТРОГО одним JSON-объектом "
    'без пояснений: {"conflict": true|false, "type": "<краткий тип расхождения '
    'или пусто>", "explanation": "<1 фраза по-русски>"}'
)


def _build_user_message(new_text: str, existing_text: str) -> str:
    return (
        f"Фрагмент A (новый):\n{new_text.strip()}\n\n"
        f"Фрагмент B (существующий):\n{existing_text.strip()}"
    )


def _parse_verdict(raw: str) -> dict:
    """Распарсить JSON-вердикт LLM терпимо к обёрткам/мусору вокруг."""
    text = raw.strip()
    # Вырезаем первый JSON-объект, если модель добавила текст вокруг.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    try:
        data = json.loads(text)
    except Exception:  # noqa: BLE001 — невалидный JSON → считаем «не уверены»
        return {"conflict": None, "type": "", "explanation": "не удалось разобрать ответ LLM"}
    return {
        "conflict": bool(data.get("conflict")) if data.get("conflict") is not None else None,
        "type": str(data.get("type", "") or ""),
        "explanation": str(data.get("explanation", "") or ""),
    }


def _llm_check(client, new_text: str, existing_text: str) -> dict:
    """Синхронная LLM-проверка конфликта (выполняется в потоке)."""
    raw = client.complete(
        system=_SYSTEM_PROMPT,
        user=_build_user_message(new_text, existing_text),
        max_tokens=256,
        temperature=0.0,
    )
    return _parse_verdict(raw)


async def detect_contradictions(
    conn: asyncpg.Connection,
    text: str,
    *,
    k: int = 5,
    exclude_doc_id: int | None = None,
) -> list[dict]:
    """Найти противоречия нового text с существующими чанками.

    Возвращает список dict по кандидатам с similarity ≥ HIGH_THRESHOLD:
    {chunk_id, doc_id, similarity, conflict, conflict_type, explanation, mode}.
    mode: "llm" (вердикт получен) | "unverified" (нет провайдера/сбой).
    Кандидаты ниже порога отбрасываются (экономия LLM). Пустой text → ValueError.
    """
    t = text.strip()
    if not t:
        raise ValueError("text must not be empty")

    hits = await search_chunks(conn, t, k=k)
    candidates = [
        h
        for h in hits
        if h["similarity"] >= HIGH_THRESHOLD
        and (exclude_doc_id is None or h["doc_id"] != exclude_doc_id)
    ]
    if not candidates:
        return []

    client = get_llm_client()
    results: list[dict] = []
    for h in candidates:
        if client is None:
            # Офлайн: подтвердить конфликт нечем — честно помечаем unverified.
            verdict = {"conflict": None, "type": "", "explanation": "LLM недоступен"}
            mode = "unverified"
        else:
            try:
                verdict = await asyncio.to_thread(_llm_check, client, t, h["text"])
                mode = "llm"
            except Exception as exc:  # noqa: BLE001 — graceful: не валим ingestion
                logger.warning("LLM contradiction check failed: %s", exc)
                verdict = {"conflict": None, "type": "", "explanation": "сбой LLM"}
                mode = "unverified"

        results.append(
            {
                "chunk_id": h["chunk_id"],
                "doc_id": h["doc_id"],
                "similarity": h["similarity"],
                "conflict": verdict["conflict"],
                "conflict_type": verdict["type"] or ("unverified" if mode == "unverified" else ""),
                "explanation": verdict["explanation"],
                "mode": mode,
            }
        )
    return results


async def record_contradiction(
    conn: asyncpg.Connection,
    chunk_id: int,
    other_chunk_id: int,
    *,
    conflict_type: str,
    resolution: str | None = None,
) -> None:
    """Зафиксировать конфликт в БД: добавить other_chunk_id в conflicts_with.

    Идемпотентно по элементу массива (array_append только если ещё нет).
    Проставляет conflict_type и (опц.) resolution.
    """
    await conn.execute(
        "UPDATE chunks SET "
        "conflicts_with = CASE WHEN $2 = ANY(conflicts_with) "
        "  THEN conflicts_with ELSE array_append(conflicts_with, $2) END, "
        "conflict_type = $3, "
        "resolution = COALESCE($4, resolution) "
        "WHERE id = $1",
        chunk_id,
        str(other_chunk_id),
        conflict_type,
        resolution,
    )

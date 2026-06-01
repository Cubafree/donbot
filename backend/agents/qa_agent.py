"""QA Agent (Этап 2) — RAG-ответ строго по найденным чанкам.

answer_question() ищет релевантные чанки через ingest.retrieval.search_chunks,
отсекает шум по порогу similarity (anti-hallucination), затем синтезирует ответ:
  - LLM (_LlmSynthesizer поверх llm.client.get_llm_client) при наличии ключа
    OPENROUTER_API_KEY / ANTHROPIC_API_KEY — режим "llm";
  - иначе детерминированный extractive fallback — режим "extractive".
Сбой LLM мягко деградирует в extractive (никогда не 500). Пустой retrieval или
всё ниже порога → честный отказ "недостаточно данных в архиве".

Синтез вынесен в общий llm.client (OpenRouter → Anthropic native → None), чтобы
qa_agent и contradiction_agent делили один провайдер. Пакеты openai/anthropic —
опциональны: import выполняется ЛЕНИВО внутри клиента, модуль работает без них.
"""

import asyncio
import os

import asyncpg

from ingest.retrieval import search_chunks
from llm.client import LLMClient, get_llm_client

# Порог similarity: чанки ниже считаются нерелевантным шумом и отбрасываются.
# Дефолт 0.2 пропускает релевантные Hash-результаты и безопасен для OpenAI.
SIMILARITY_THRESHOLD = float(os.getenv("ASK_SIMILARITY_THRESHOLD", "0.2"))

# Лимит длины extractive-выжимки.
_EXTRACTIVE_MAX_CHARS = 1200

# System-промпт (фиксированный, anti-hallucination) — дословно из §1.5 дизайна.
_SYSTEM_PROMPT = (
    "Ты — архивный ассистент по донским поселениям (1500–1900). Отвечай "
    "ИСКЛЮЧИТЕЛЬНО на основе приведённых ниже фрагментов архива. Запрещено "
    "добавлять факты, которых нет во фрагментах, и опираться на общие знания. "
    "Если во фрагментах нет ответа — прямо скажи «во фрагментах нет данных для "
    "ответа». Если данные неполны или противоречивы — укажи это явно. Где "
    "уместно, ссылайся на номер фрагмента [1], [2], .... Отвечай кратко и "
    "по-русски."
)


def _refuse() -> dict:
    """Честный отказ при недостатке данных (контракт Этапа 2)."""
    return {
        "answer": "недостаточно данных в архиве",
        "citations": [],
        "confidence": 0.0,
        "used_chunks": 0,
        "refused": True,
        "mode": "refused",
    }


def _confidence(chunks: list[dict]) -> float:
    """Уверенность = similarity лучшего подтверждающего чанка, кламп в [0,1]."""
    top = max(h["similarity"] for h in chunks)
    return max(0.0, min(1.0, float(top)))


def _synthesize_extractive(chunks: list[dict], *, max_chars: int = _EXTRACTIVE_MAX_CHARS) -> str:
    """Детерминированная выжимка: конкатенация топ-чанков с нумерацией [i].

    chunks уже отсортированы по similarity desc (search_chunks гарантирует).
    Префикс-нумерация [i] совпадает с порядком citations (консистентность).
    """
    parts = []
    for i, h in enumerate(chunks, 1):
        snippet = h["text"].strip()
        parts.append(f"[{i}] {snippet}")
    text = "\n\n".join(parts)
    return text[:max_chars]


def _build_user_message(question: str, chunks: list[dict]) -> str:
    """Сформировать user-сообщение с пронумерованными фрагментами (§1.5)."""
    lines = [f"Вопрос: {question}", "", "Фрагменты архива:"]
    for i, h in enumerate(chunks, 1):
        lines.append(
            f"[{i}] (doc {h['doc_id']}, chunk {h['chunk_id']}, "
            f"similarity {h['similarity']:.3f})"
        )
        lines.append(h["text"].strip())
        lines.append("")
    return "\n".join(lines).rstrip()


class _LlmSynthesizer:
    """Синтезатор ответа поверх общего LLMClient (OpenRouter/Anthropic).

    Блокирующий complete() вызывается через asyncio.to_thread; ретраи на
    429/5xx уже внутри клиента (llm.client._retry_call).
    """

    def __init__(self, client: LLMClient):
        self._client = client

    async def synthesize(self, question: str, chunks: list[dict]) -> str:
        user = _build_user_message(question, chunks)
        return await asyncio.to_thread(
            self._client.complete,
            system=_SYSTEM_PROMPT,
            user=user,
            max_tokens=1024,
            temperature=0.0,
        )


def _get_synthesizer() -> _LlmSynthesizer | None:
    """LLM-синтезатор при наличии ключа провайдера, иначе None (→ extractive)."""
    client = get_llm_client()
    if client is None:
        return None
    return _LlmSynthesizer(client)


async def _synthesize_llm(
    provider: _LlmSynthesizer, question: str, chunks: list[dict]
) -> str:
    """LLM-синтез с graceful degrade в extractive при любом сбое."""
    try:
        answer = await provider.synthesize(question, chunks)
    except Exception:  # noqa: BLE001 — мягко деградируем, не 500
        return ""
    return answer


async def answer_question(
    conn: asyncpg.Connection,
    question: str,
    *,
    k: int = 5,
    period_from: int | None = None,
    period_to: int | None = None,
) -> dict:
    """Ответить на вопрос строго по найденным чанкам архива.

    Возвращает dict с ключами answer, citations, confidence, used_chunks,
    refused, mode. Пустой вопрос → ValueError. Пустой retrieval или всё ниже
    SIMILARITY_THRESHOLD → честный отказ (_refuse).
    """
    # Валидация на границе (в /ask отсечёт Pydantic, но агент защищается сам).
    q = question.strip()
    if not q:
        raise ValueError("question must not be empty")

    hits = await search_chunks(
        conn, q, k=k, period_from=period_from, period_to=period_to
    )

    # Анти-галлюцинация: оставляем только чанки выше порога similarity.
    relevant = [h for h in hits if h["similarity"] >= SIMILARITY_THRESHOLD]
    if not hits or not relevant:
        return _refuse()

    # Выбор синтезатора: LLM при наличии ключа, иначе extractive.
    provider = _get_synthesizer()
    mode = "extractive"
    answer = ""
    if provider is not None:
        answer = await _synthesize_llm(provider, q, relevant)
        if answer:
            mode = "llm"
    # Пустой ответ LLM (сбой/пусто) → мягкая деградация в extractive.
    if not answer:
        answer = _synthesize_extractive(relevant)
        mode = "extractive"

    # citations строятся ТОЛЬКО из relevant (прошедших порог).
    citations = [
        {
            "doc_id": h["doc_id"],
            "chunk_id": h["chunk_id"],
            "similarity": h["similarity"],
        }
        for h in relevant
    ]

    return {
        "answer": answer,
        "citations": citations,
        "confidence": _confidence(relevant),
        "used_chunks": len(relevant),
        "refused": False,
        "mode": mode,
    }

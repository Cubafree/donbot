"""Search Agent (Этап 2) — RAG-ответ строго по найденным чанкам.

answer_question() ищет релевантные чанки через ingest.retrieval.search_chunks,
отсекает шум по порогу similarity (anti-hallucination), затем синтезирует ответ:
  - Claude (ClaudeSynthesizer) при наличии ANTHROPIC_API_KEY — режим "llm";
  - иначе детерминированный extractive fallback — режим "extractive".
Сбой LLM мягко деградирует в extractive (никогда не 500). Пустой retrieval или
всё ниже порога → честный отказ "недостаточно данных в архиве".

Зеркалит паттерн фабрики get_embedder() (OpenAI vs Hash). Пакет anthropic —
опционален: import выполняется ЛЕНИВО внутри ClaudeSynthesizer, модуль
импортируется и работает без него.
"""

import asyncio
import os

import asyncpg

from ingest.retrieval import search_chunks

# Порог similarity: чанки ниже считаются нерелевантным шумом и отбрасываются.
# Дефолт 0.2 пропускает релевантные Hash-результаты и безопасен для OpenAI.
SIMILARITY_THRESHOLD = float(os.getenv("ASK_SIMILARITY_THRESHOLD", "0.2"))

# Параметры ретраев Claude (зеркало OpenAIEmbedder._embed_raw).
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 1.0  # секунды (экспоненциальный backoff)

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


class ClaudeSynthesizer:
    """Синтезатор ответа через Anthropic Claude.

    import anthropic выполняется ЛЕНИВО внутри synthesize(), чтобы модуль
    импортировался без установленного пакета (по образцу OpenAIEmbedder).
    Реализованы ретраи (3 попытки) на 429/5xx с экспоненциальной задержкой.
    Блокирующий SDK вызывается через asyncio.to_thread.
    """

    def __init__(self, api_key: str, model: str | None = None):
        self._api_key = api_key
        self._model = model or os.getenv(
            "ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"
        )

    def _generate(self, question: str, chunks: list[dict]) -> str:
        """Синхронный вызов SDK с ретраями (выполняется в потоке)."""
        import anthropic  # ленивый импорт: пакет опционален

        client = anthropic.Anthropic(api_key=self._api_key)
        user_message = _build_user_message(question, chunks)

        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                resp = client.messages.create(
                    model=self._model,
                    max_tokens=1024,
                    temperature=0,
                    system=_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_message}],
                )
                # Склеиваем текстовые блоки ответа.
                parts = [
                    getattr(block, "text", "")
                    for block in resp.content
                    if getattr(block, "type", None) == "text"
                ]
                return "".join(parts).strip()
            except Exception as exc:  # noqa: BLE001 — фильтруем по типу ниже
                last_exc = exc
                rate_limit_error = getattr(anthropic, "RateLimitError", ())
                status_error = getattr(anthropic, "APIStatusError", ())
                status = getattr(exc, "status_code", None)

                # Повторяем 429 (RateLimitError) и серверные 5xx (APIStatusError).
                retryable = False
                if isinstance(exc, rate_limit_error):
                    retryable = True
                elif isinstance(exc, status_error) and (
                    status is None or status >= 500
                ):
                    retryable = True

                if not retryable or attempt == _MAX_RETRIES - 1:
                    raise
                import time

                time.sleep(_RETRY_BASE_DELAY * (2 ** attempt))
        # Недостижимо, но на всякий случай.
        raise last_exc  # type: ignore[misc]

    async def synthesize(self, question: str, chunks: list[dict]) -> str:
        """Асинхронная обёртка: блокирующий SDK через asyncio.to_thread."""
        return await asyncio.to_thread(self._generate, question, chunks)


def _get_synthesizer() -> ClaudeSynthesizer | None:
    """Claude-синтезатор при наличии ANTHROPIC_API_KEY, иначе None (→ extractive)."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    return ClaudeSynthesizer(api_key=api_key)  # ленивый import anthropic внутри


async def _synthesize_llm(
    provider: ClaudeSynthesizer, question: str, chunks: list[dict]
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

    # Выбор синтезатора: Claude при наличии ключа, иначе extractive.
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

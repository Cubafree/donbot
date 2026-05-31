"""Эмбеддеры текста (Этап 1).

Единый интерфейс получения 1536-мерных эмбеддингов. В онлайне используется
OpenAI (text-embedding-3-small, 1536d), в офлайне — детерминированный
HashEmbedder (lexical feature hashing) для smoke-тестов без сети.

Выбор провайдера: get_embedder() — OpenAIEmbedder при наличии OPENAI_API_KEY,
иначе HashEmbedder.

Формат передачи вектора в asyncpg: register_vector (пакет pgvector) — вектор
передаётся как numpy/list, регистрация типа выполняется в ingest/retrieval
через pgvector.asyncpg.register_vector(conn). Этот модуль возвращает векторы
как list[float] (длиной ровно 1536).
"""

import hashlib
import math
import os
import time
from typing import Protocol

import numpy as np

# Размерность эмбеддинга, согласованная со схемой chunks.embedding vector(1536).
EMBEDDING_DIM = 1536

# Модель OpenAI с выходной размерностью 1536.
OPENAI_MODEL = "text-embedding-3-small"

# Параметры ретраев OpenAI.
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 1.0  # секунды (экспоненциальный backoff)

# Сколько бакетов задействует один токен в HashEmbedder.
_HASH_BUCKETS_PER_TOKEN = 3


class Embedder(Protocol):
    """Протокол эмбеддера: одиночный и батч-вызовы."""

    def embed_text(self, text: str) -> list[float]:
        """Эмбеддинг одного текста (ровно EMBEDDING_DIM значений)."""
        ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Эмбеддинг батча текстов."""
        ...


class OpenAIEmbedder:
    """Эмбеддер на OpenAI text-embedding-3-small (1536d).

    import openai выполняется лениво внутри методов, чтобы модуль импортировался
    без установленного пакета openai. Реализованы ретраи (3 попытки) на ошибки
    429 и 5xx с экспоненциальной задержкой.
    """

    def __init__(self, api_key: str, model: str = OPENAI_MODEL):
        self._api_key = api_key
        self._model = model

    def _client(self):
        """Ленивая инициализация клиента OpenAI."""
        import openai  # ленивый импорт: пакет опционален

        return openai.OpenAI(api_key=self._api_key)

    def _embed_raw(self, texts: list[str]) -> list[list[float]]:
        """Батч-вызов OpenAI с ретраями на 429/5xx."""
        import openai  # ленивый импорт для типов исключений

        client = self._client()
        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                resp = client.embeddings.create(model=self._model, input=texts)
                # Порядок результата соответствует порядку входа.
                return [item.embedding for item in resp.data]
            except Exception as exc:  # noqa: BLE001 — фильтруем по типу ниже
                last_exc = exc
                rate_limit_error = getattr(openai, "RateLimitError", ())
                status_error = getattr(openai, "APIStatusError", ())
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
                time.sleep(_RETRY_BASE_DELAY * (2 ** attempt))
        # Недостижимо, но на всякий случай.
        raise last_exc  # type: ignore[misc]

    def embed_text(self, text: str) -> list[float]:
        vector = self._embed_raw([text])[0]
        assert len(vector) == EMBEDDING_DIM, (
            f"OpenAI вернул размерность {len(vector)}, ожидалось {EMBEDDING_DIM}"
        )
        return vector

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._embed_raw(texts)
        for vector in vectors:
            assert len(vector) == EMBEDDING_DIM, (
                f"OpenAI вернул размерность {len(vector)}, ожидалось {EMBEDDING_DIM}"
            )
        return vectors


class HashEmbedder:
    """Детерминированный lexical fallback на feature hashing.

    ВНИМАНИЕ: это lexical fallback только для офлайн-тестирования, НЕ настоящая
    семантика. Похожие по лексике тексты дают близкие векторы (общие токены
    попадают в одни и те же бакеты), но синонимы/перефразирование не улавливаются.

    Алгоритм: токенизация (переиспользуем _tokenize из ingest.dedup), каждый
    токен раскладывается в 2–3 бакета [0, 1536) со знаком ±1 (старший бит хеша),
    аккумуляция в numpy-вектор 1536, затем L2-нормализация.
    """

    def __init__(self, dim: int = EMBEDDING_DIM):
        self._dim = dim

    def _embed_one(self, text: str) -> list[float]:
        # Ленивый импорт токенайзера из модуля дедупликации — единый словарь токенов.
        from ingest.dedup import _tokenize

        vector = np.zeros(self._dim, dtype=np.float64)
        for token in _tokenize(text):
            for bucket_no in range(_HASH_BUCKETS_PER_TOKEN):
                # Отдельный хеш на каждый бакет токена.
                seed = f"{token}#{bucket_no}".encode("utf-8")
                digest = hashlib.sha1(seed).digest()
                h = int.from_bytes(digest, "big")
                index = h % self._dim
                # Знак из старшего бита хеша.
                sign = 1.0 if (h >> (len(digest) * 8 - 1)) & 1 else -1.0
                vector[index] += sign

        # L2-нормализация (нулевой вектор остаётся нулевым).
        norm = math.sqrt(float(np.dot(vector, vector)))
        if norm > 0.0:
            vector /= norm
        result = vector.tolist()
        assert len(result) == EMBEDDING_DIM, (
            f"HashEmbedder дал размерность {len(result)}, ожидалось {EMBEDDING_DIM}"
        )
        return result

    def embed_text(self, text: str) -> list[float]:
        return self._embed_one(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


def get_embedder() -> Embedder:
    """Фабрика эмбеддера: OpenAI при наличии ключа, иначе lexical fallback."""
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return OpenAIEmbedder(api_key=api_key)
    return HashEmbedder()

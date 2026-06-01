"""Единый LLM-клиент (Этап 2).

Абстракция текстового синтеза для агентов (qa_agent, contradiction_agent).
Провайдер выбирается по образцу get_embedder():

    OpenRouter (приоритет) → Anthropic native → None (офлайн).

OpenRouter — основной путь: пользователь использует Claude через OpenRouter,
у которого OpenAI-совместимый API (тот же пакет openai с другим base_url и
именем модели вида "anthropic/claude-3.5-sonnet"). Native Anthropic оставлен
как резерв. Если ключей нет — get_llm_client() возвращает None, и вызывающий
агент деградирует в детерминированный офлайн-режим (extractive / unverified).

Все клиенты СИНХРОННЫ (SDK блокирующие). Async-агенты оборачивают complete()
в asyncio.to_thread. Ретраи на 429/5xx вынесены в общий _retry_call().
"""

import os
import time
from typing import Callable, Protocol, TypeVar

# OpenAI-совместимый шлюз OpenRouter.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Дефолтные модели (переопределяются env).
DEFAULT_OPENROUTER_MODEL = "anthropic/claude-3.5-sonnet"
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-sonnet-latest"

# Параметры ретраев (зеркало OpenAIEmbedder._embed_raw).
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 1.0  # секунды (экспоненциальный backoff)

T = TypeVar("T")


class LLMClient(Protocol):
    """Протокол синхронного LLM-клиента."""

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Вернуть текст ответа модели по system+user сообщениям."""
        ...


def _retry_call(fn: Callable[[], T], *, status_attr: str = "status_code") -> T:
    """Выполнить fn с ретраями на 429 и 5xx (экспоненциальный backoff).

    Универсально для openai/anthropic SDK: тип исключения не известен заранее,
    поэтому решение о повторе принимается по коду статуса (атрибут status_code)
    и текстовым признакам rate-limit. Неретраябельные ошибки пробрасываются.
    """
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 — решаем ретрай по статусу ниже
            last_exc = exc
            status = getattr(exc, status_attr, None) or getattr(
                exc, "status", None
            )
            name = type(exc).__name__.lower()
            retryable = (
                (isinstance(status, int) and (status == 429 or status >= 500))
                or "ratelimit" in name
                or "timeout" in name
                or "apiconnection" in name
            )
            if not retryable or attempt == _MAX_RETRIES - 1:
                raise
            time.sleep(_RETRY_BASE_DELAY * (2 ** attempt))
    # Недостижимо, но на всякий случай.
    raise last_exc  # type: ignore[misc]


class OpenRouterClient:
    """Клиент Claude (и др.) через OpenRouter — OpenAI-совместимый API.

    Использует пакет openai с base_url OpenRouter. import openai — ленивый
    (пакет опционален). Модель задаётся env OPENROUTER_MODEL.
    """

    def __init__(self, api_key: str, model: str | None = None):
        self._api_key = api_key
        self._model = model or os.getenv(
            "OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL
        )

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        import openai  # ленивый импорт: пакет опционален

        client = openai.OpenAI(
            api_key=self._api_key, base_url=OPENROUTER_BASE_URL
        )

        def _call():
            resp = client.chat.completions.create(
                model=self._model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return resp.choices[0].message.content or ""

        return _retry_call(_call).strip()


class AnthropicClient:
    """Резервный клиент Anthropic native (если задан только ANTHROPIC_API_KEY)."""

    def __init__(self, api_key: str, model: str | None = None):
        self._api_key = api_key
        self._model = model or os.getenv(
            "ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL
        )

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        import anthropic  # ленивый импорт: пакет опционален

        client = anthropic.Anthropic(api_key=self._api_key)

        def _call():
            resp = client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            parts = [
                getattr(block, "text", "")
                for block in resp.content
                if getattr(block, "type", None) == "text"
            ]
            return "".join(parts)

        return _retry_call(_call).strip()


def get_llm_client() -> LLMClient | None:
    """Фабрика LLM-клиента: OpenRouter → Anthropic → None (офлайн).

    OpenRouter приоритетен (основной путь пользователя для Claude). Если ни
    одного ключа нет — None, и агент деградирует в детерминированный режим.
    """
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    if openrouter_key:
        return OpenRouterClient(api_key=openrouter_key)

    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key:
        return AnthropicClient(api_key=anthropic_key)

    return None

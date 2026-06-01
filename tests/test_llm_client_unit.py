"""Юнит-тесты общего LLM-клиента backend/llm/client.py (Этап 2).

Без сети: проверяется фабрика get_llm_client() (приоритет OpenRouter →
Anthropic → None), дефолтная модель OpenRouter и логика ретраев _retry_call
(ретраябельные статусы повторяются, неретраябельные пробрасываются сразу).
"""

import pytest

from llm import client as llm_client
from llm.client import (
    DEFAULT_OPENROUTER_MODEL,
    AnthropicClient,
    OpenRouterClient,
    _retry_call,
    get_llm_client,
)


@pytest.fixture
def no_keys(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return None


# ---------------------------------------------------------------------------
# Фабрика: приоритет провайдеров
# ---------------------------------------------------------------------------
def test_factory_none_without_keys(no_keys):
    assert get_llm_client() is None


def test_factory_prefers_openrouter(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "an-key")
    c = get_llm_client()
    assert isinstance(c, OpenRouterClient)


def test_factory_anthropic_fallback(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "an-key")
    c = get_llm_client()
    assert isinstance(c, AnthropicClient)


def test_openrouter_default_model(monkeypatch):
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    c = OpenRouterClient(api_key="x")
    assert c._model == DEFAULT_OPENROUTER_MODEL


def test_openrouter_model_from_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", "anthropic/claude-3-opus")
    c = OpenRouterClient(api_key="x")
    assert c._model == "anthropic/claude-3-opus"


# ---------------------------------------------------------------------------
# Ретраи
# ---------------------------------------------------------------------------
def test_retry_success_first_try():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        return "ok"

    assert _retry_call(fn) == "ok"
    assert calls["n"] == 1


def test_retry_non_retryable_raises_immediately(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    class _Err(Exception):
        status_code = 400  # bad request — не ретраябельно

    def fn():
        calls["n"] += 1
        raise _Err("bad")

    with pytest.raises(_Err):
        _retry_call(fn)
    assert calls["n"] == 1  # без повторов


def test_retry_retryable_then_success(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    class _Rate(Exception):
        status_code = 429

    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise _Rate("rate limited")
        return "recovered"

    assert _retry_call(fn) == "recovered"
    assert calls["n"] == 3


def test_retry_exhausts_and_raises(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    class _ServerErr(Exception):
        status_code = 503

    def fn():
        calls["n"] += 1
        raise _ServerErr("server down")

    with pytest.raises(_ServerErr):
        _retry_call(fn)
    assert calls["n"] == 3  # _MAX_RETRIES попыток

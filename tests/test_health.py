"""Интеграционный тест health-эндпоинта API «Донской Архивариус» (Этап 0).

Требует поднятого стека (docker compose up): API на http://localhost:8000,
доступные Postgres и Elasticsearch. Запуск только юнит-тестов исключает этот
файл: pytest -m "not integration".

Параметры адреса API берутся из окружения с дефолтами для локального стека.
"""

import os

import httpx
import pytest

# Базовый URL API (env override для CI / иной конфигурации).
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
HEALTH_URL = f"{API_BASE_URL}/health"

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_health_returns_200():
    """GET /health возвращает HTTP 200 при здоровом стеке."""
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(HEALTH_URL)
    assert resp.status_code == 200, (
        f"Ожидался 200, получен {resp.status_code}: {resp.text}"
    )


@pytest.mark.asyncio
async def test_health_payload_structure():
    """Тело ответа содержит status и блок services с postgres/elasticsearch."""
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(HEALTH_URL)
    data = resp.json()

    # Верхнеуровневые поля.
    assert "status" in data, "Отсутствует поле status"
    assert "services" in data, "Отсутствует блок services"

    services = data["services"]
    assert "postgres" in services, "Отсутствует services.postgres"
    assert "elasticsearch" in services, "Отсутствует services.elasticsearch"


@pytest.mark.asyncio
async def test_health_services_up():
    """При здоровом стеке оба сервиса должны быть up, общий статус ok."""
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(HEALTH_URL)
    data = resp.json()

    assert data["status"] == "ok", f"Ожидался status=ok, получен {data['status']}"
    assert data["services"]["postgres"] == "up", "Postgres не в статусе up"
    assert data["services"]["elasticsearch"] == "up", "Elasticsearch не в статусе up"

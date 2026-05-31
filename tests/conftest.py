"""Общая конфигурация pytest для тестов «Донской Архивариус» (Этап 0).

Добавляет каталог backend/ в sys.path, чтобы юнит-тесты могли импортировать
модули вида `ingest.dedup` без установки пакета. Также объявляет маркер
`integration` для интеграционных тестов, требующих поднятого стека.
"""

import sys
from pathlib import Path

# Корень репозитория = на уровень выше каталога tests/.
ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"

# Делаем backend/ импортируемым (для `import ingest.dedup`).
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def pytest_configure(config):
    """Регистрация кастомного маркера integration.

    Интеграционные тесты требуют запущенного стека (docker compose up):
    Postgres на 5432, Elasticsearch на 9200, API на 8000.
    Запуск только юнит-тестов: pytest -m "not integration".
    """
    config.addinivalue_line(
        "markers",
        "integration: тест требует поднятого стека (Postgres/Elasticsearch/API)",
    )

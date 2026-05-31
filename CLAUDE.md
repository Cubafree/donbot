# CLAUDE.md — Донской Архивариус

Рабочая памятка для будущих сессий Claude Code в этом проекте. Источник правды по
продукту — [`docs/donskoj_arhivarius_spec.md`](docs/donskoj_arhivarius_spec.md).

## Что это

Историко-геоаналитическая RAG-система (Ростовская обл., 1500–1900). Текстовые
источники → чанки с метаданными периода → pgvector → семантический retrieval →
RAG-ответ с цитатами и анти-галлюцинацией. Цель — вероятностная KDE-карта
расселения (Этап 4). Подробный статус — [`README.md`](README.md).

## Архитектура (ключевые контракты)

- `backend/main.py` — FastAPI. `lifespan` кладёт `app.state.pool` (asyncpg) и
  `app.state.embedder` (синглтон). Эндпоинты: `/health`, `/ingest`, `/search`,
  `/ask`. Отказ Search Agent = **200 c `refused=true`**, не 4xx/5xx.
- `ingest/embedder.py` — `get_embedder()`: `OpenAIEmbedder` при `OPENAI_API_KEY`,
  иначе `HashEmbedder` (детерминированный lexical fallback, 1536-dim, L2-норма).
  `EMBEDDING_DIM = 1536`.
- `ingest/retrieval.py` — `search_chunks(conn, query, *, k, period_from,
  period_to)`. HNSW cosine (`<=>`), `SET LOCAL hnsw.ef_search=40`,
  `similarity = 1 - distance`. Фильтр периода — **пост-фильтр в Python** (берём
  `k*4` кандидатов). Точная SQL-фильтрация отложена.
- `agents/search_agent.py` — `answer_question(...)`. Анти-галлюцинация: чанки ниже
  `SIMILARITY_THRESHOLD` (env `ASK_SIMILARITY_THRESHOLD`, дефолт 0.2) отбрасываются;
  пустой retrieval/всё ниже порога → `_refuse()` («недостаточно данных в архиве»).
  Синтез: `ClaudeSynthesizer` при `ANTHROPIC_API_KEY` (ленивый `import anthropic`),
  иначе extractive. Сбой LLM → graceful degrade в extractive.
- `agents/ingestion_agent.py` — `ingest_url` (Crawl4AI, ленивый), `ingest_pdf`
  (PyMuPDF), внутренний `_ingest_text`. Транзакция, dedup → status
  `ingested|duplicate|empty`, синтетический ключ `pdf://sha256`.
- `ingest/dedup.py` — `url_hash`, `doc_fingerprint`, `content_simhash`,
  `is_duplicate`.
- `ingest/okn_loader.py` — `parse_okn` (фильтрует записи без координат),
  `load_settlements` (full-refresh `DELETE ... source_ids LIKE 'okn:%'` + INSERT).
- `scripts/init.sql` — 5 таблиц; `chunks.embedding vector(1536)`, HNSW-индекс
  `idx_chunks_embedding (vector_cosine_ops, m=16, ef_construction=64)`.

### Паттерн fallback (важно соблюдать)

Любой внешний провайдер опционален: работает при наличии API-ключа, иначе —
детерминированный offline-режим. Так офлайн-тесты воспроизводимы без сети и
ключей. Зеркаль это для новых агентов (embedder ↔ synthesizer ↔ web search).

## Запуск и тесты

```bash
docker compose up -d --build          # поднять стек (нужен запущенный Docker Desktop)
open -a Docker                        # если демон выключен — запустить и подождать docker info
POSTGRES_HOST=localhost pytest        # полный набор (integration требует Postgres)
pytest -m "not integration"           # только юниты, без БД/сети
```

- **Тестовый venv**: хостовый Python (3.13/3.14) несовместим с пинами проекта
  (numpy 1.26.4 нет колёс). Для прогона тестов используется `.venv-test`
  (python3.13, незакреплённые зависимости) — НЕ трогать пины проекта ради него.
- pytest-asyncio в **strict**-режиме: async-фикстуры помечать
  `@pytest_asyncio.fixture` (не `@pytest.fixture`), async-тесты —
  `@pytest.mark.asyncio`.
- Integration-тесты самоочищаются в teardown (DELETE documents → CASCADE +
  DELETE seen_documents). Не оставляй демо-данные в БД — они ломают smoke-тесты
  (казачий демо-док перебивает топ retrieval'а).
- `scripts/populate.py` вне compose требует `POSTGRES_PASSWORD` и `POSTGRES_HOST=localhost`
  в окружении (compose подставляет их из `.env` сам).

## Конвенции

- Комментарии на русском, идентификаторы на английском.
- Секреты только в `.env` (gitignored, репозиторий публичный — никогда не
  коммитить ключи/пароли). `.env.example` — шаблон.
- Файлы < 500 строк. Не плодить абстракции сверх задачи. Валидация на границах.
- Код в `backend/` (`agents/`, `ingest/`), скрипты в `scripts/`, тесты в `tests/`,
  документы в `docs/`. Ничего рабочего в корень.

## Рабочий процесс swarm (раздел 9 спека)

Роли: PM (Lead = основной поток) → Architecture (ревью ДО реализации) →
Backend/Frontend (параллельно) → Testing (блокирует переход этапа).

**Ограничение среды (проверено):** субагенты имеют только Read/Write/Edit — без
Bash, SendMessage и ruflo-памяти. Поэтому **Lead делает ВСЕ запуски** (docker,
pytest, psql, живой HTTP) и всю координацию. Субагенты только генерируют
код/тесты/дизайн против задокументированных контрактов; межагентный SendMessage
из глобального CLAUDE.md технически недоступен. Спавнить лучше: architect
(foreground, выдаёт дизайн-документ в `docs/`) → затем backend + tester
параллельно от этого дизайна.

Переход к следующему этапу — только по явной команде пользователя
(«поднимай команду на Этап N»), не автоматически.

## Дорожная карта (статус в README)

0 ✅ инфраструктура · 1 ✅ ingestion · 2 🟡 частично (есть `/ask`+populate;
**нет** web-search Tavily/Яндекс, contradiction_agent, confidence_agent, профилей
культур, ~200 источников) · 3 ⬜ карты · 4 ⬜ Analysis+UI · 5 ⬜ валидация.

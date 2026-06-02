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
- `llm/client.py` — `get_llm_client()`: `OpenRouterClient` при `OPENROUTER_API_KEY`
  (приоритет; openai SDK с base_url OpenRouter, модель `OPENROUTER_MODEL`,
  дефолт `anthropic/claude-3.5-sonnet`) → `AnthropicClient` при `ANTHROPIC_API_KEY`
  → `None` (офлайн). Синхронный `complete(*, system, user, max_tokens, temperature)`,
  ретраи 429/5xx в `_retry_call`. **Общий** для qa_agent и contradiction_agent.
- `agents/qa_agent.py` — `answer_question(...)` (бывший search_agent). Анти-галлюцинация:
  чанки ниже `SIMILARITY_THRESHOLD` (env `ASK_SIMILARITY_THRESHOLD`, дефолт 0.2)
  отбрасываются; пустой retrieval/всё ниже порога → `_refuse()` («недостаточно
  данных в архиве»). Синтез: `_LlmSynthesizer` поверх `get_llm_client()` (через
  `asyncio.to_thread`), иначе extractive. Сбой LLM → graceful degrade в extractive.
  `main.py /ask` импортирует отсюда.
- `agents/search_agent.py` — **веб-поиск** (§3.3): `discover_sources(theme, *,
  max_results)` → URL-кандидаты. RU-запросы → Яндекс XML (`YANDEX_XML_USER/KEY`),
  EN → Tavily (`TAVILY_API_KEY`); оба на stdlib urllib, async через to_thread.
  Темы в `THEME_QUERIES` (cossacks/german_colonies/armenians/kalmyks/nogais).
  Дедуп по URL (макс. score), сортировка desc. Нет ключей → `[]` (graceful).
- `agents/contradiction_agent.py` — `detect_contradictions(conn, text, *, k,
  exclude_doc_id)`. semantic search → similarity ≥ `CONTRADICTION_HIGH` (0.85)
  → LLM-проверка конфликта (JSON-вердикт через get_llm_client), < `LOW` (0.7)
  пропуск. Офлайн/сбой LLM → `mode="unverified"`. `record_contradiction()` пишет
  в `chunks.conflicts_with/conflict_type/resolution`.
- `agents/confidence_agent.py` — `compute_confidence(source_type, date_published)`:
  иерархия весов §3.4 (`SOURCE_WEIGHTS`, дефолт 0.5) × модификатор давности
  (`recency_modifier`, [0.95,1.05]), clamp [0,1]. `apply_confidence(conn, doc_id)`
  проставляет `confidence_score`/`source_weight` чанкам документа.
- `agents/ingestion_agent.py` — `ingest_url` (Crawl4AI, ленивый), `ingest_pdf`
  (PyMuPDF), внутренний `_ingest_text`. Транзакция, dedup → status
  `ingested|duplicate|empty`, синтетический ключ `pdf://sha256`.
- `ingest/dedup.py` — `url_hash`, `doc_fingerprint`, `content_simhash`,
  `is_duplicate`; Этап 3: `perceptual_hash(image)` (imagehash+Pillow ленивые,
  иначе `sha256(image)[:16]`, 16 hex), `is_duplicate_map(conn, *, image_hash,
  year, publisher, scale)` (phash ≤ `MAP_PHASH_THRESHOLD=5` ИЛИ метаданные).
- `ingest/okn_loader.py` — `parse_okn` (фильтрует записи без координат),
  `load_settlements` (full-refresh `DELETE ... source_ids LIKE 'okn:%'` + INSERT).
- `ingest/map_processor.py` (Этап 3) — **чистый** модуль (без БД/ES). `OcrBackend`
  Protocol (`extract_toponyms(image, *, hint_bbox)`), `Toponym`/`MapResult`
  датаклассы, `OfflineGeojsonBackend` (A: sidecar `list[dict]`; B: эвристика по
  `text_layer`, координаты None). `get_ocr_backend(sidecar, *, text_layer)` —
  дефолт офлайн; `OCR_BACKEND=mapkurator|vision` → стабы (raise в `__init__`) →
  ловится → офлайн (паттерн fallback). `extract_map_images` (fitz ленивый),
  `process_map(pdf_content, *, image, metadata, sidecar, backend)`, `to_geojson`
  (Feature `coordinates [lon,lat]` RFC 7946, `geometry=None` без привязки;
  properties `name/year/source_map_id/kind/confidence`).
- `ingest/map_writer.py` (Этап 3) — `store_map(conn, result)` (idempotent через
  `is_duplicate_map` → `{status: ingested|duplicate, map_id, toponym_count}`;
  транзакция `maps` + производные TEXT[] по kind + `map_toponyms`),
  `fetch_map_geojson(conn, map_id)`.
- `ingest/map_index.py` (Этап 3) — ES на **httpx** (НЕ пакет elasticsearch),
  `MAP_TOPONYMS_INDEX` (env `ES_MAP_INDEX`), `_DEFAULT_ES_URL` (env
  `ELASTICSEARCH_URL`, дефолт `http://elasticsearch:9200` — с хоста нужен
  `localhost:9200`). `ensure_index(client, *, base_url)`, `index_map_toponyms(conn,
  map_id, *, base_url)` (читает БД → `_bulk?refresh=true`, `_id=f"{map_id}:{tid}"`),
  `search_maps_by_toponym(query, *, k, fuzziness="AUTO", base_url)`. ES недоступен
  → `False`/`0`/`[]` (graceful, не исключение).
- `scripts/init.sql` — 6 таблиц; `chunks.embedding vector(1536)`, HNSW-индекс
  `idx_chunks_embedding (vector_cosine_ops, m=16, ef_construction=64)`;
  `map_toponyms` (FK→maps ON DELETE CASCADE, lon/lat FLOAT, confidence CHECK[0,1]).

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

0 ✅ инфраструктура · 1 ✅ ingestion · 2 ✅ pipeline §3.3 (qa_agent `/ask`,
web-search Tavily/Яндекс, contradiction_agent, confidence_agent, профили культур,
populate; LLM через OpenRouter). База наполнена через `populate_web.py`
(Tavily + Hash-эмбеддинги, **гео-фильтр `_region_relevance`** против дрейфа
веб-поиска): ~50 веб-источников / ~1500 чанков + 6 ОКН. Спековая цель «~200» —
вопрос дальнейших прогонов, не кода. Яндекс XML отключён (токен — Cloud API-key,
несовместим с legacy XML). · 3 ✅ карты (pluggable OCR-каркас, phash-дедуп,
ES-индекс топонимов; критерий готовности достигнут на sidecar-фикстуре, реальные
карты не приобретены — лицензии/доступность Стрельбицкого/retromap откладываются).
· 4 ⬜ Analysis+UI · 5 ⬜ валидация.

**Наполнение базы:** `POSTGRES_HOST=localhost POPULATE_PER_THEME=25 PYTHONPATH=backend
.venv-test/bin/python scripts/populate_web.py` (после `set -a && . ./.env && set +a`).
Идемпотентно (дедуп по URL/контенту). Hash-эмбеддинги → бесплатно, LLM-бюджет цел.

**Наполнение карт (Этап 3):** `POSTGRES_HOST=localhost ELASTICSEARCH_URL=http://localhost:9200
PYTHONPATH=backend .venv-test/bin/python scripts/populate_maps.py`. Пока `SEED_MAPS`
пуст → «зелёный» no-op. Реальные карты класть в `data/seed/maps/` (PDF + sidecar
GeoJSON), заполнить `SEED_MAPS`. Прогон тестов Этапа 3 с ES: добавить
`ELASTICSEARCH_URL=http://localhost:9200` к pytest (иначе индекс/поиск идут на
`elasticsearch:9200` внутри compose). Тест 16 без ES — skip, не fail.

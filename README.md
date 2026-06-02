# Донской Архивариус

Историко-геоаналитическая RAG-система для построения **вероятностной карты
расселения** на территории Ростовской области в период **1500–1900 гг.** Карты,
геоданные и письменные источники объединяются в взвешенные гипотезы с указанием
источников и уровня достоверности.

Полная проектная спецификация (источник правды):
[`docs/donskoj_arhivarius_spec.md`](docs/donskoj_arhivarius_spec.md).

> Каждая точка карты — не утверждение факта, а **взвешенная гипотеза** с
> источниками. Система не заменяет историко-культурную экспертизу.

## Стек

| Слой | Технология |
|------|-----------|
| Backend | Python 3.12 + FastAPI |
| Векторная БД | PostgreSQL 16 + pgvector (HNSW, cosine) |
| Полнотекст | Elasticsearch 8.15 |
| Эмбеддинги | OpenAI `text-embedding-3-small` (1536) или offline Hash-fallback |
| LLM-синтез | Claude через OpenRouter (приоритет) / Anthropic native / extractive-fallback |
| Веб-поиск | Tavily (EN) + Яндекс XML (RU), опционально |
| PDF | PyMuPDF (fitz) |
| Краулинг | Crawl4AI (опционально) |
| Карта UI | Leaflet.js (один HTML-файл) |
| Оркестрация | docker-compose |

## Статус разработки

| Этап | Описание | Статус |
|------|----------|--------|
| 0 | Инфраструктура (compose, схема БД, health, dedup, карта) | ✅ готово |
| 1 | Базовый ingestion (chunker, embedder, retrieval, ingestion_agent) | ✅ готово |
| 2 | Search Agent + наполнение базы | ✅ готово (см. ниже) |
| 3 | Pipeline карт (mapKurator OCR, phash, ES-индекс топонимов) | ⬜ не начат |
| 4 | Analysis Agent + интерфейс (KDE heatmap, /explain, белые пятна) | ⬜ не начат |
| 5 | Валидация (Golden Dataset, accuracy > 70%) | ⬜ не начат |

### Что именно сделано в Этапе 2

Агентский pipeline §3.3 спека реализован полностью; LLM-синтез идёт через
**OpenRouter** (Claude по OpenAI-совместимому API), с резервом native Anthropic
и детерминированным офлайн-fallback.

**Реализовано:**
- `backend/llm/client.py` — общий LLM-клиент: OpenRouter (`OPENROUTER_API_KEY`,
  приоритет) → Anthropic native (`ANTHROPIC_API_KEY`) → None (офлайн). Ретраи
  на 429/5xx. Используется qa_agent и contradiction_agent.
- `backend/agents/search_agent.py` — **веб-поиск источников** (§3.3):
  `discover_sources(theme)` формулирует запросы RU + EN по культурным темам
  (казаки, немецкие колонии, армяне, калмыки, ногайцы), Tavily (EN) + Яндекс XML
  (RU), дедуп по URL и сортировка по score. Без ключей — пустой список (graceful).
- `backend/agents/contradiction_agent.py` — поиск противоречий: semantic search
  → при similarity ≥ 0.85 LLM-проверка конфликта, < 0.7 пропуск (экономия ~80%),
  офлайн → «unverified». `record_contradiction()` пишет в `chunks.conflicts_with`.
- `backend/agents/confidence_agent.py` — иерархия весов источников §3.4 +
  модификатор давности публикации → `confidence_score` (`apply_confidence()`).
- `backend/agents/qa_agent.py` — RAG-ответчик `answer_question()` (бывший
  search_agent) с **анти-галлюцинацией**: порог similarity (env
  `ASK_SIMILARITY_THRESHOLD`, дефолт 0.2), честный отказ «недостаточно данных в
  архиве», цитаты только из подтверждающих чанков; синтез через общий LLM-клиент,
  иначе extractive; сбой LLM деградирует мягко, не 500. `POST /ask` в `main.py`.
- `scripts/populate.py` — идемпотентное наполнение: bulk-ingest seed-источников
  + загрузка `known_settlements` из ОКН-фикстуры.
- `scripts/populate_web.py` — веб-наполнение: `discover_sources` (Tavily) →
  лёгкий HTTP-fetch → `_ingest_text` (Hash-эмбеддинги, без LLM-бюджета). **Гео-
  фильтр релевантности** `_region_relevance` отсекает дрейф веб-поиска на «не те»
  регионы (немцы в Луизиане/Техасе, ногайцы в Казахстане): страница обязана
  упоминать донской/ростовский регион ≥ `POPULATE_MIN_REGION_HITS` (дефолт 3)
  раз, иначе пропуск до записи в архив.
- `docs/culture_profiles.md` — профили 7 культурных групп (§5.1) для RAG-контекста
  и формулировки поисковых запросов.

**Наполнение базы (на текущий момент):** прогнаны Tavily-поиск + веб-fetch по
5 темам (cossacks/german_colonies/armenians/kalmyks/nogais) → **~50 веб-
источников / ~1500 чанков** (Хвалынские/Черноморские немцы, Нахичевань-на-Дону,
Азовская крепость, Новочеркасск, Старочеркасская, Калмыцкое ханство, Ногайская
орда и др.) + 6 ОКН-поселений. Эмбеддинги — Hash (офлайн, без OpenAI). Спековая
цель «~200 источников» — вопрос дальнейших прогонов/ключей, не кода; pipeline
готов и покрыт офлайн-тестами. RU-поиск через Яндекс XML отключён (выданный
токен — Yandex Cloud API-key, несовместим с legacy XML user+key). Дизайн
RAG-части — [`docs/STAGE2_DESIGN.md`](docs/STAGE2_DESIGN.md).

## Быстрый старт

```bash
cp .env.example .env          # заполнить POSTGRES_PASSWORD, опц. ANTHROPIC_API_KEY
docker compose up -d --build  # postgres + elasticsearch + backend
curl localhost:8000/health    # {"status":"ok",...}
```

### API

```bash
# Ingest PDF
curl -X POST localhost:8000/ingest -F "file=@doc.pdf;type=application/pdf"
# Ingest по URL (требует crawl4ai из requirements-optional.txt)
curl -X POST localhost:8000/ingest -H 'Content-Type: application/json' -d '{"url":"https://..."}'
# Семантический поиск
curl -G localhost:8000/search --data-urlencode "q=казачьи станицы" --data-urlencode "k=5"
# RAG-вопрос с цитатами и анти-галлюцинацией
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"Где располагались казачьи станицы?","k":3}'
```

### Наполнение базы

```bash
POSTGRES_HOST=localhost POSTGRES_PASSWORD=... PYTHONPATH=backend python scripts/populate.py
```

Идемпотентно: PDF дедуплицируются, `known_settlements` грузятся full-refresh из
ОКН-фикстуры (`tests/fixtures/okn_sample.json`).

## Тесты

```bash
# Юниты (без БД и сети)
pytest -m "not integration"
# Полный набор (требует поднятого Postgres со схемой)
POSTGRES_HOST=localhost pytest
```

Текущее покрытие: 90 юнит-тестов (chunker/embedder/dedup/qa_agent/search_agent/
contradiction_agent/confidence_agent/llm_client) + integration smoke по
db/health/retrieval/ask/populate. Integration-тесты самоочищаются в teardown.

## Структура

```
backend/
  main.py                  FastAPI: /health /ingest /search /ask
  llm/
    client.py              общий LLM-клиент (OpenRouter → Anthropic → офлайн)
  agents/
    ingestion_agent.py     ingest_url / ingest_pdf
    search_agent.py        discover_sources (веб-поиск Tavily + Яндекс XML)
    qa_agent.py            answer_question (RAG + anti-hallucination)
    contradiction_agent.py detect_contradictions (semantic + LLM-проверка)
    confidence_agent.py    confidence_score (иерархия весов §3.4 + давность)
  ingest/
    chunker.py             разбивка на чанки + извлечение периодов
    embedder.py            OpenAI / Hash-fallback (1536-dim)
    retrieval.py           search_chunks (HNSW cosine + фильтр периода)
    dedup.py               url_hash / doc_fingerprint / simhash
    okn_loader.py          parse_okn / load_settlements
scripts/
  init.sql                 схема (documents, chunks, maps, known_settlements, seen_documents)
  populate.py              идемпотентное наполнение
frontend/index.html        Leaflet-карта + слайдер 1500–1900
tests/                     pytest (юниты + integration smoke)
docs/                      спецификация + дизайн-документы + профили культур
```

## Конвенции

- Комментарии на русском, идентификаторы на английском.
- Секреты только в `.env` (gitignored). `.env.example` — шаблон.
- Файлы < 500 строк. Валидация на границах системы.
- Паттерн fallback: внешний провайдер (OpenAI/Claude) при наличии ключа, иначе
  детерминированный offline-режим — для воспроизводимых офлайн-тестов.

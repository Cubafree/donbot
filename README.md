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
| LLM-синтез | Anthropic Claude (опционально) или extractive-fallback |
| PDF | PyMuPDF (fitz) |
| Краулинг | Crawl4AI (опционально) |
| Карта UI | Leaflet.js (один HTML-файл) |
| Оркестрация | docker-compose |

## Статус разработки

| Этап | Описание | Статус |
|------|----------|--------|
| 0 | Инфраструктура (compose, схема БД, health, dedup, карта) | ✅ готово |
| 1 | Базовый ingestion (chunker, embedder, retrieval, ingestion_agent) | ✅ готово |
| 2 | Search Agent + наполнение базы | 🟡 частично (см. ниже) |
| 3 | Pipeline карт (mapKurator OCR, phash, ES-индекс топонимов) | ⬜ не начат |
| 4 | Analysis Agent + интерфейс (KDE heatmap, /explain, белые пятна) | ⬜ не начат |
| 5 | Валидация (Golden Dataset, accuracy > 70%) | ⬜ не начат |

### Что именно сделано в Этапе 2 (и расхождение со спецификацией)

**Реализовано:**
- `backend/agents/search_agent.py` — RAG-ответчик `answer_question()` поверх
  retrieval Этапа 1 с **анти-галлюцинацией**: порог similarity (env
  `ASK_SIMILARITY_THRESHOLD`, дефолт 0.2), честный отказ
  «недостаточно данных в архиве», цитаты только из подтверждающих чанков.
  Синтез через Claude при `ANTHROPIC_API_KEY`, иначе детерминированный
  extractive-fallback; сбой LLM мягко деградирует, не 500.
- `POST /ask` в `backend/main.py`.
- `scripts/populate.py` — идемпотентное наполнение: bulk-ingest seed-источников
  + загрузка `known_settlements` из ОКН-фикстуры.

**Расхождение со спецификацией (раздел 8 → Этап 2):** спек определяет
«Search Agent» как агент **веб-поиска** (Tavily + Яндекс XML, возврат URL), а
полный Этап 2 включает также `contradiction_agent`, `confidence_agent`, профили
культур и ~200 источников в базе. Эти компоненты **ещё не реализованы**.
Построенный `/ask`-ответчик — полезный слой (заготовка под Analysis Agent
Этапа 4), но критерий готовности спекового Этапа 2 («~200 источников,
contradiction detection») пока не выполнен. См.
[`docs/STAGE2_DESIGN.md`](docs/STAGE2_DESIGN.md) для дизайна реализованной части.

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

Текущее покрытие: 83 теста (юниты chunker/embedder/dedup/search_agent +
integration smoke по db/health/retrieval/ask/populate). Integration-тесты
самоочищаются в teardown.

## Структура

```
backend/
  main.py                  FastAPI: /health /ingest /search /ask
  agents/
    ingestion_agent.py     ingest_url / ingest_pdf
    search_agent.py        answer_question (RAG + anti-hallucination)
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
docs/                      спецификация + дизайн-документы
```

## Конвенции

- Комментарии на русском, идентификаторы на английском.
- Секреты только в `.env` (gitignored). `.env.example` — шаблон.
- Файлы < 500 строк. Валидация на границах системы.
- Паттерн fallback: внешний провайдер (OpenAI/Claude) при наличии ключа, иначе
  детерминированный offline-режим — для воспроизводимых офлайн-тестов.

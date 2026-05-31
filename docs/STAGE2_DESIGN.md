# Этап 2 — Search Agent + наполнение базы (дизайн)

Рабочий чертёж для backend-агента. Этапы 0–1 завершены и работают. Здесь —
точные контракты, имена файлов, пороги и тест-кейсы. Прод-код не пишется здесь.

## 0. Цели и принципы

1. **Search Agent** (`backend/agents/search_agent.py`) — RAG-ответ строго по
   найденным чанкам, с честным отказом при недостатке данных
   (anti-hallucination — критическое требование проекта).
2. **Эндпоинт** `POST /ask` в `backend/main.py`.
3. **Наполнение** `scripts/populate.py` — идемпотентный bulk-ingest + загрузка
   `known_settlements`.

Зеркалим существующий паттерн `get_embedder()` (OpenAI vs Hash fallback):
LLM-синтез доступен → Claude; ключа нет → детерминированный extractive fallback.
Ленивый импорт `anthropic` (как `import openai`/`import fitz`/`crawl4ai`).

---

## 1. Search Agent — `backend/agents/search_agent.py`

### 1.1 Публичный контракт

```python
async def answer_question(
    conn: asyncpg.Connection,
    question: str,
    *,
    k: int = 5,
    period_from: int | None = None,
    period_to: int | None = None,
) -> dict:
    ...
```

Возвращает dict (ключи строго фиксированы — под Pydantic `AskResponse`):

```python
{
    "answer": str,            # текст ответа или "недостаточно данных в архиве"
    "citations": list[dict],  # [{ "doc_id": int, "chunk_id": int, "similarity": float }]
    "confidence": float,      # [0.0, 1.0]
    "used_chunks": int,       # сколько чанков прошли порог и пошли в синтез
    "refused": bool,          # True → честный отказ
    "mode": str,              # "llm" | "extractive" | "refused" (диагностика провайдера)
}
```

`mode` не требуется условием, но полезен для тестов/наблюдаемости (зеркалит
дух health-payload). Если backend-агент хочет минимализма — допустимо опустить
`mode`, оставив 5 обязательных ключей.

### 1.2 Алгоритм

```
1. q = question.strip(); если пусто → ValueError (валидация на границе; в /ask
   это уже отсечёт Pydantic min_length=1, но агент защищается сам).
2. hits = await search_chunks(conn, q, k=k, period_from=period_from,
                              period_to=period_to)
3. relevant = [h for h in hits if h["similarity"] >= SIMILARITY_THRESHOLD]
4. Анти-галлюцинация (gate):
   если not hits  ИЛИ  not relevant:
       return _refuse()         # см. 1.4
5. provider = _get_synthesizer()   # Claude если ANTHROPIC_API_KEY иначе None
   если provider is not None:
       answer = await _synthesize_llm(provider, q, relevant)   # mode="llm"
   иначе:
       answer = _synthesize_extractive(relevant)               # mode="extractive"
6. citations = [{"doc_id","chunk_id","similarity"} for h in relevant]
7. confidence = _confidence(relevant)
8. return {answer, citations, confidence, used_chunks=len(relevant),
           refused=False, mode}
```

Важно: **citations строятся только из `relevant`** (прошедших порог), не из всех
`hits`. Это гарантия, что каждое утверждение опирается на показанный фрагмент.

### 1.3 Порог similarity

```python
SIMILARITY_THRESHOLD = float(os.getenv("ASK_SIMILARITY_THRESHOLD", "0.2"))
```

Обоснование: smoke-тест показывает, что `HashEmbedder` даёт топ-similarity
~0.44 для релевантного и заметно ниже для нерелевантного (lexical fallback,
не настоящая семантика). Порог **0.2** пропускает релевантные Hash-результаты,
но отсекает «пустой шум» (similarity → 0 при отсутствии общей лексики). С
OpenAI-эмбеддингами релевантные cosine-similarity обычно 0.3–0.8, так что 0.2
безопасен и для онлайна. Порог вынесен в env (`ASK_SIMILARITY_THRESHOLD`),
чтобы поднять его для OpenAI без правки кода. **Не** хардкодить два разных
порога по типу эмбеддера — единый env-порог проще и предсказуемее.

### 1.4 Отказ (`_refuse`)

```python
def _refuse() -> dict:
    return {
        "answer": "недостаточно данных в архиве",
        "citations": [],
        "confidence": 0.0,
        "used_chunks": 0,
        "refused": True,
        "mode": "refused",
    }
```

Текст отказа фиксирован дословно (контракт условия Этапа 2).

### 1.5 LLM-синтез через Claude (`_synthesize_llm`)

- Провайдер выбирается фабрикой по образцу `get_embedder()`:

```python
def _get_synthesizer():
    """Claude-синтезатор при наличии ANTHROPIC_API_KEY, иначе None (→ extractive)."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    return ClaudeSynthesizer(api_key=api_key)   # ленивый import anthropic внутри
```

- `ClaudeSynthesizer.synthesize(question, chunks) -> str`:
  - Ленивый `import anthropic` **внутри метода** (пакет опционален; модуль
    должен импортироваться без него — как `OpenAIEmbedder._client`).
  - Модель: `os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")`.
  - `max_tokens` ~ 1024, `temperature=0` (детерминизм, меньше выдумок).
  - Ретраи 429/5xx по образцу `OpenAIEmbedder._embed_raw` (3 попытки,
    экспоненциальный backoff). Если синтез падает окончательно →
    **graceful degrade в extractive**, НЕ 500 (отвечаем всегда, мягко).
  - Вызов синхронного SDK обернуть в `asyncio.to_thread(...)`, т.к.
    `answer_question` — async, а `anthropic.Anthropic` клиент блокирующий.

#### System-промпт (фиксированный, anti-hallucination)

```
Ты — архивный ассистент по донским поселениям (1500–1900). Отвечай ИСКЛЮЧИТЕЛЬНО
на основе приведённых ниже фрагментов архива. Запрещено добавлять факты,
которых нет во фрагментах, и опираться на общие знания. Если во фрагментах нет
ответа — прямо скажи «во фрагментах нет данных для ответа». Если данные неполны
или противоречивы — укажи это явно. Где уместно, ссылайся на номер фрагмента
[1], [2], .... Отвечай кратко и по-русски.
```

#### Формат user-сообщения

```
Вопрос: {question}

Фрагменты архива:
[1] (doc {doc_id}, chunk {chunk_id}, similarity {similarity:.3f})
{text}

[2] (doc ...)
{text}
...
```

Нумерация `[i]` 1-based и соответствует порядку `relevant` (по убыванию
similarity). Это позволяет модели ссылаться на фрагменты, а нам — сопоставлять
с `citations`.

### 1.6 Extractive fallback (`_synthesize_extractive`)

Детерминированно, без сети (зеркало `HashEmbedder`):

```python
def _synthesize_extractive(chunks: list[dict], *, max_chars: int = 1200) -> str:
    # chunks уже отсортированы по similarity desc (search_chunks гарантирует).
    parts = []
    for i, h in enumerate(chunks, 1):
        snippet = h["text"].strip()
        parts.append(f"[{i}] {snippet}")
    text = "\n\n".join(parts)
    return text[:max_chars]   # мягкая выжимка: топ-чанки конкатенацией
```

- Префикс-нумерация `[i]` совпадает с порядком `citations` (консистентность).
- Усечение по `max_chars` (дефолт 1200) — чтобы ответ не разрастался.
- Никакого LLM — ответ воспроизводим в офлайн-тестах.

### 1.7 Confidence (`_confidence`)

```python
def _confidence(chunks: list[dict]) -> float:
    # Берём similarity лучшего чанка как базу уверенности, клампим в [0,1].
    top = max(h["similarity"] for h in chunks)
    return max(0.0, min(1.0, float(top)))
```

Простой и честный сигнал: уверенность = similarity лучшего подтверждающего
фрагмента. (Опционально backend-агент может усреднить top-N — но дефолт =
top-1, чтобы не завышать на хвосте.) Одинаков для llm/extractive режимов —
confidence отражает **retrieval-качество**, а не «красноречие» LLM.

### 1.8 Импорты и зависимости

- `import asyncpg`, `import os`, `import asyncio`.
- `from ingest.retrieval import search_chunks` (НЕ обращаться к pgvector/SQL
  напрямую — повторное использование контракта Этапа 1).
- `anthropic` — ленивый импорт внутри `ClaudeSynthesizer`; добавить
  `anthropic` в `requirements` как опциональную (по образцу openai/crawl4ai).
- Никаких глобальных синглтонов синтезатора — фабрика вызывается на запрос
  (дёшево; ключ читается из env). Допустимо кэшировать клиент в `app.state`
  по аналогии с `app.state.embedder`, но это не обязательно для Этапа 2.

---

## 2. Эндпоинт `POST /ask` — `backend/main.py`

### 2.1 Pydantic-модели (рядом с `SearchHit`/`SearchResponse`)

```python
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    period_from: int | None = None
    period_to: int | None = None

class Citation(BaseModel):
    doc_id: int
    chunk_id: int
    similarity: float

class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float
    used_chunks: int
    refused: bool
    mode: str | None = None   # опционально; см. 1.1
```

### 2.2 Хендлер

```python
from agents.search_agent import answer_question

@app.post("/ask", response_model=AskResponse)
async def ask(request: Request, body: AskRequest):
    pool: asyncpg.Pool = request.app.state.pool
    async with pool.acquire() as conn:
        result = await answer_question(
            conn,
            body.question,
            k=body.k,
            period_from=body.period_from,
            period_to=body.period_to,
        )
    return AskResponse(**result)
```

- Зеркалит `/search`: `pool.acquire()`, делегирование в agent-функцию,
  упаковка в response_model.
- Пустой `question` → 422 (Pydantic `min_length=1`), как `/search` q.
- Отказ Search Agent — это **200 с `refused=True`**, НЕ 4xx/5xx (честный
  ответ — валидный ответ).
- LLM-сбой деградирует в extractive внутри агента → эндпоинт 5xx не
  отдаёт (кроме отказа пула/БД).

---

## 3. Наполнение базы — `scripts/populate.py`

### 3.1 Назначение

CLI-скрипт `python scripts/populate.py`: идемпотентный bulk-ingest seed-источников
+ загрузка `known_settlements`. Безопасен к повторному запуску (dedup Этапа 1 +
full-refresh ОКН).

### 3.2 Структура

```python
import asyncio, os, logging
import asyncpg
from agents.ingestion_agent import ingest_pdf, ingest_url
from ingest.okn_loader import parse_okn, load_settlements

logger = logging.getLogger("populate")

# Seed-список. PDF — по локальным путям; web — по URL (graceful skip без crawl4ai).
SEED_PDFS: list[str] = [
    # "data/seed/<file>.pdf",   # заполнить реальными путями PDF
]
SEED_URLS: list[str] = [
    # "https://...",            # web-режим: RuntimeError → skip с логом
]
OKN_FIXTURE = os.getenv(
    "OKN_FIXTURE", "tests/fixtures/okn_sample.json"
)  # дефолт — существующая фикстура
```

### 3.3 Пул соединений (переиспользование паттерна main.py)

```python
def _pool_kwargs() -> dict:
    return dict(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "donskoy"),
        user=os.getenv("POSTGRES_USER", "donskoy"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
        min_size=1, max_size=5,
    )
```

Дефолт host=`localhost` (скрипт обычно гоняется снаружи compose; внутри —
переопределяется env `POSTGRES_HOST=postgres`). Пароль — из env (тест-стек
использует `donskoy_local_dev`).

### 3.4 Главный поток (idempotent)

```python
async def populate() -> dict:
    pool = await asyncpg.create_pool(**_pool_kwargs())
    stats = {"pdf_ingested": 0, "pdf_duplicate": 0, "pdf_failed": 0,
             "url_ingested": 0, "url_skipped": 0, "settlements": 0}
    try:
        async with pool.acquire() as conn:
            # 1) PDF: читаем байты, ingest_pdf (dedup внутри → повтор безопасен).
            for path in SEED_PDFS:
                try:
                    with open(path, "rb") as f:
                        content = f.read()
                    res = await ingest_pdf(conn, content, source_type="pdf-seed")
                    _bump(stats, "pdf", res["status"])   # ingested|duplicate|empty
                except FileNotFoundError:
                    logger.warning("PDF not found, skip: %s", path)
                    stats["pdf_failed"] += 1
                except Exception as exc:
                    logger.error("PDF ingest failed %s: %s", path, exc)
                    stats["pdf_failed"] += 1

            # 2) URL: web-режим может быть недоступен (crawl4ai не установлен).
            for url in SEED_URLS:
                try:
                    res = await ingest_url(conn, url, source_type="web-seed")
                    if res["status"] in ("ingested",):
                        stats["url_ingested"] += 1
                    else:
                        stats["url_skipped"] += 1   # duplicate/empty
                except RuntimeError as exc:
                    # crawl4ai not installed → graceful skip, НЕ падаем.
                    logger.warning("web ingest unavailable, skip %s: %s", url, exc)
                    stats["url_skipped"] += 1

            # 3) known_settlements: full-refresh из фикстуры (идемпотентно).
            raw = _load_okn_json(OKN_FIXTURE)       # json.load
            records = parse_okn(raw)                 # фильтрует записи без координат
            stats["settlements"] = await load_settlements(conn, records)
    finally:
        await pool.close()
    logger.info("populate done: %s", stats)
    return stats

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(populate())
```

### 3.5 Гарантии идемпотентности

| Источник | Механизм повторной безопасности |
|----------|---------------------------------|
| PDF | `is_duplicate` по url_hash(`pdf://sha256`)/fingerprint → status `duplicate`, чанки не дублируются |
| URL | то же + `RuntimeError`-skip когда crawl4ai отсутствует |
| ОКН | `load_settlements` делает `DELETE ... source_ids LIKE 'okn:%'` + bulk INSERT (full-refresh) — повтор даёт тот же набор |

Запуск `python scripts/populate.py` дважды подряд → второй прогон: PDF
`duplicate`, ОКН пере-загружены в идентичный набор. Нулевой рост дублей.

### 3.6 Замечания

- НЕ хардкодить endpoint okn.donland.ru (формат не подтверждён, см. docstring
  `okn_loader`) — берём из локальной фикстуры по умолчанию; реальный источник
  подключается позже сменой `OKN_FIXTURE`/добавлением загрузчика.
- `SEED_PDFS`/`SEED_URLS` оставить пустыми/закомментированными с TODO до
  появления реальных данных — скрипт корректно отрабатывает и с пустыми
  списками (загрузит только ОКН). Это валидный «зелёный» прогон.
- `_load_okn_json` — `json.load(open(path, encoding="utf-8"))`; путь относительный
  резолвить от корня репозитория (или принимать абсолютный через env).

---

## 4. Тест-кейсы

### 4.1 Юнит (без сети и без БД) — `tests/test_search_agent_unit.py`

Подменяем `search_chunks` (monkeypatch) фиктивными hits; `ANTHROPIC_API_KEY`
снят → ветка extractive (детерминизм).

1. **refuse_on_empty** — `search_chunks` → `[]` ⇒ `refused=True`,
   `answer=="недостаточно данных в архиве"`, `citations==[]`, `confidence==0.0`,
   `used_chunks==0`.
2. **refuse_below_threshold** — все hits `similarity < 0.2` ⇒ отказ (как выше).
3. **extractive_answer** — hits с `similarity>=0.2` ⇒ `refused=False`,
   `mode=="extractive"`, `answer` содержит текст топ-чанка, `citations`
   длиной == числу прошедших порог, каждый citation = `{doc_id,chunk_id,similarity}`.
4. **citations_match_relevant** — при смеси (часть выше, часть ниже порога) в
   `citations` попадают только прошедшие порог; `used_chunks` совпадает.
5. **confidence_equals_top_similarity** — `confidence == max(similarity)`,
   склампленный в [0,1].
6. **threshold_from_env** — `ASK_SIMILARITY_THRESHOLD` поднимает планку
   (monkeypatch env) и отсекает раньше проходившие hits.
7. **empty_question_raises** — `answer_question(conn, "  ")` → `ValueError`.
8. **llm_failure_degrades_to_extractive** — фиктивный синтезатор кидает
   исключение ⇒ ответ не 500, `mode=="extractive"`, `refused==False`.
   (Подменить `_get_synthesizer` на падающий стаб.)

### 4.2 Integration (`@pytest.mark.integration`) — `tests/test_ask_smoke.py`

Паттерн из `test_retrieval_smoke.py`: фикстура `pg_conn`, ингест 2 контрастных
образцов с UUID-маркером, **самоочистка в teardown** (DELETE documents → CASCADE
+ DELETE seen_documents). Без `OPENAI_API_KEY`/`ANTHROPIC_API_KEY` → Hash +
extractive.

9. **ask_returns_grounded_answer** — `answer_question(conn, "казачьи станицы на
   Дону")` ⇒ `refused==False`, `citations` непусты, хотя бы один citation
   ссылается на казачий `doc_id`, `answer` содержит казачью лексику.
10. **ask_refuses_on_irrelevant** — запрос с лексикой, отсутствующей в корпусе
    (напр. «космодром спутник орбита») ⇒ `refused==True` (Hash-similarity ниже
    порога), `citations==[]`.
11. **ask_period_filter** — `period_from/period_to`, не пересекающиеся с
    периодами чанков, сужают/обнуляют результат ⇒ либо отказ, либо только чанки
    в периоде (проверка проброса фильтра в `search_chunks`).

### 4.3 Integration — `tests/test_populate_smoke.py`

12. **populate_loads_settlements** — `populate()` (или прямой
    `load_settlements(conn, parse_okn(fixture))`) загружает ОКН; в
    `known_settlements` появляются записи с `source_ids @> '{okn:ro}'`; запись
    «без координат» из фикстуры отфильтрована (parse_okn). Teardown: DELETE по
    `source_ids LIKE 'okn:%'` (или повторный full-refresh пустым — но безопаснее
    явная очистка маркированных okn-строк).
13. **populate_idempotent** — двойной вызов `populate()` ⇒ число okn-строк
    одинаково (full-refresh), счётчик дублей PDF растёт, чанки не дублируются.

### 4.4 Эндпоинт (опционально, httpx/ASGITransport) — `tests/test_ask_endpoint.py`

14. **post_ask_empty_question_422** — пустой `question` ⇒ 422.
15. **post_ask_shape** — валидное тело ⇒ 200 и JSON со всеми ключами
    `AskResponse`. (Можно с monkeypatch `answer_question`, без БД.)

---

## 5. Критерий готовности Этапа 2 (Definition of Done)

- [ ] `backend/agents/search_agent.py` реализует `answer_question` с контрактом
      из §1.1; модуль импортируется без `anthropic`.
- [ ] Анти-галлюцинация: пустой retrieval ИЛИ всё ниже `SIMILARITY_THRESHOLD`
      ⇒ `refused=True`, `answer=="недостаточно данных в архиве"`,
      `citations==[]`, `confidence==0.0`.
- [ ] При наличии `ANTHROPIC_API_KEY` — синтез Claude с system-промптом из §1.5;
      без ключа — детерминированный extractive fallback; сбой LLM деградирует в
      extractive (не 500).
- [ ] `POST /ask` в `main.py` с `AskRequest`/`AskResponse`; пустой вопрос → 422;
      отказ → 200 c `refused=True`.
- [ ] `scripts/populate.py` запускается `python scripts/populate.py`,
      переиспользует пул asyncpg, идемпотентен (повтор не плодит дубли/строки),
      web-режим без crawl4ai → graceful skip с логом, ОКН грузятся из фикстуры.
- [ ] Юнит-тесты §4.1 проходят при `pytest -m "not integration"` (без сети/БД).
- [ ] Integration-тесты §4.2–4.3 проходят на поднятом Postgres c самоочисткой.
- [ ] `pytest -m "not integration"` зелёный; `ruff`/линт без новых ошибок;
      файлы < 500 строк.

---

## 6. Карта файлов Этапа 2

| Файл | Действие | Содержание |
|------|----------|------------|
| `backend/agents/search_agent.py` | NEW | `answer_question`, `_get_synthesizer`, `ClaudeSynthesizer`, `_synthesize_llm/_extractive`, `_confidence`, `_refuse`, `SIMILARITY_THRESHOLD` |
| `backend/main.py` | EDIT | `AskRequest`/`Citation`/`AskResponse`, `POST /ask` |
| `scripts/populate.py` | NEW | `populate()`, `_pool_kwargs`, `_load_okn_json`, seed-списки |
| `tests/test_search_agent_unit.py` | NEW | юнит §4.1 |
| `tests/test_ask_smoke.py` | NEW | integration §4.2 |
| `tests/test_populate_smoke.py` | NEW | integration §4.3 |
| `tests/test_ask_endpoint.py` | NEW (опц.) | §4.4 |
| `requirements*.txt` | EDIT | `anthropic` (опциональная, как openai/crawl4ai) |

Реальные seed-PDF/URL и боевой ОКН-источник подключаются позже — каркас
работает и на пустых seed-списках (грузит ОКН из фикстуры).

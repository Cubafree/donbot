# Этап 3 — Pipeline карт (дизайн)

Рабочий чертёж для backend- и tester-агентов. Этапы 0–2 завершены и работают.
Здесь — точные контракты, имена файлов, имена ES-индекса/полей, формат GeoJSON,
пороги и тест-кейсы. Прод-код в этом документе НЕ пишется.

Источник правды по продукту — [`donskoj_arhivarius_spec.md`](donskoj_arhivarius_spec.md)
(§2.1 карта/KDE, §4.2 источники карт, §10 чек-лист Этапа 3, §11 риск
кириллического OCR). Образец формата — [`STAGE2_DESIGN.md`](STAGE2_DESIGN.md).

---

## 0. Цели и принципы

1. **`backend/ingest/map_processor.py`** — извлечение изображений карт из PDF
   (PyMuPDF), pluggable OCR-каркас (`OcrBackend` Protocol) для извлечения
   топонимов, вывод в **GeoJSON FeatureCollection**, запись в `maps`.
2. **`backend/ingest/map_index.py`** — Elasticsearch-индекс топонимов карт:
   маппинг с fuzzy-поиском, bulk-индексация, запрос поиска по топониму на
   `httpx` (без пакета `elasticsearch`).
3. **phash-дедуп карт** (`backend/ingest/dedup.py`) — перцептивный хеш
   изображения + дедуп метаданных (год + издатель + масштаб).
4. **`scripts/populate_maps.py`** — загрузчик карт из источника (Стрельбицкий /
   retromap.ru / David Rumsey). Запуск делает Lead.
5. **Изменение схемы**: новая таблица `map_toponyms` (топоним + координаты для
   GeoJSON), идемпотентный `ALTER`/`CREATE` в `init.sql`.

### Принцип fallback (обязателен к соблюдению)

Зеркалим существующий паттерн проекта (`get_embedder()`: OpenAI ↔ Hash;
синтезатор: LLM ↔ extractive; web-search: Tavily/Яндекс ↔ `[]`):

| Провайдер | Онлайн (есть ключ/пакет) | Офлайн-fallback (дефолт) |
|-----------|--------------------------|--------------------------|
| OCR топонимов | `MapKuratorBackend` / `VisionOcrBackend` (заглушки) | `OfflineGeojsonBackend` (детерминированный) |
| phash | `imagehash`+`Pillow` (perceptual) | детерминированный sha-based fallback |
| Elasticsearch | реальный ES по `ELASTICSEARCH_URL` | graceful skip (логи, индексация no-op) |
| Загрузчик карт | сеть к источнику + crawl | локальная фикстура PDF/GeoJSON |

Критерий готовности Этапа 3 достигается **полностью офлайн** на дефолтном
бэкенде — без тяжёлых зависимостей, без сети, без обученного OCR.

### Критерий готовности (Definition of Done, из §10 спеки)

> «Топонимы из карты извлекаются в GeoJSON, индексируются, поиск по топониму
> находит карту».

Дизайн ведёт ровно к этому: `process_map(...)` → `MapResult` с GeoJSON →
`index_map_toponyms(...)` → `search_maps_by_toponym("Черкасскъ")` возвращает
карту-источник. Проверяется integration-тестом §6.2 на дефолтном офлайн-стеке.

---

## 1. OCR-каркас и обработка карт — `backend/ingest/map_processor.py`

### 1.1 Протокол `OcrBackend` (pluggable интерфейс)

```python
from typing import Protocol, runtime_checkable

@runtime_checkable
class OcrBackend(Protocol):
    """Извлекатель топонимов из изображения карты.

    Реализации: офлайн-дефолт (OfflineGeojsonBackend) и подключаемые позже
    MapKuratorBackend / VisionOcrBackend. Контракт един для всех.
    """

    def extract_toponyms(
        self,
        image: bytes,
        *,
        hint_bbox: tuple[float, float, float, float] | None = None,
    ) -> list["Toponym"]:
        """Вернуть список топонимов с координатами (или None-координатами).

        image — байты изображения карты (PNG/JPEG).
        hint_bbox — гео-границы карты (lon_min, lat_min, lon_max, lat_max) для
        перевода пиксельных координат в гео; None если привязки нет.
        Реализация ОБЯЗАНА быть детерминированной либо явно офлайн-fallback'ить.
        """
        ...
```

### 1.2 Датаклассы `Toponym` и `MapResult`

```python
from dataclasses import dataclass, field

@dataclass
class Toponym:
    """Один извлечённый топоним карты."""
    name: str                       # как распознан (дореформенная орфография ок)
    lon: float | None = None        # долгота WGS84; None если привязки нет
    lat: float | None = None        # широта WGS84
    kind: str = "settlement"        # settlement | river | road (для maps.*)
    confidence: float = 0.5         # уверенность OCR/привязки [0,1]

@dataclass
class MapResult:
    """Результат обработки одной карты."""
    image_hash: str                 # phash (или fallback) изображения
    title: str | None = None
    year: int | None = None
    publisher: str | None = None
    scale: str | None = None
    region: str | None = None
    description_text: str | None = None
    toponyms: list[Toponym] = field(default_factory=list)
    source_id: int | None = None    # documents.id (карта-источник), nullable
```

Производные для `maps.*` (вычисляются из `toponyms` по `kind`):
`settlements = [t.name for t in toponyms if t.kind=="settlement"]`,
аналогично `rivers`, `roads`.

### 1.3 Дефолтный офлайн-бэкенд `OfflineGeojsonBackend`

Детерминированный, без сети и тяжёлых зависимостей. Два режима ввода (приоритет
сверху вниз):

```python
class OfflineGeojsonBackend:
    """Офлайн OCR-бэкенд по умолчанию (детерминированный).

    Режим A (ручной/sidecar): рядом с источником лежит GeoJSON/JSON со
    списком топонимов и координат — читается напрямую, OCR не выполняется.
    Режим B (эвристика): если sidecar отсутствует, простой текстовый
    экстрактор по слою текста PDF (fitz get_text) находит токены, похожие на
    топонимы; координаты = None (топоним без привязки всё равно индексируется).
    """

    def __init__(self, sidecar: list[dict] | None = None) -> None:
        # sidecar — заранее распарсенный список {name, lon?, lat?, kind?, confidence?}
        self._sidecar = sidecar

    def extract_toponyms(self, image, *, hint_bbox=None) -> list[Toponym]:
        if self._sidecar is not None:
            return [self._toponym_from_record(r) for r in self._sidecar]
        return self._heuristic_from_image(image, hint_bbox)
```

- **Режим A (sidecar)** — основной офлайн-путь. Координаты заданы человеком/
  фикстурой → честный GeoJSON Point. Это путь, которым достигается критерий
  готовности без OCR-зависимостей.
- **Режим B (эвристика)** — запасной. Топонимы извлекаются эвристикой
  (например, токены с заглавной буквы, отфильтрованные стоп-словами; либо
  по списку якорных топонимов региона по образцу `_REGION_ANCHORS_*` из
  `scripts/populate_web.py`). Координаты `None` — топоним всё равно
  индексируется по имени (fuzzy-поиск находит карту и без точки на карте).
- `_heuristic_from_image` принимает байты изображения, но в офлайн-режиме
  работает по тексту, который передан рядом (см. `process_map` ниже передаёт
  слой текста PDF) — изображение нужно лишь для phash.

### 1.4 Заглушки подключаемых бэкендов (контракт, НЕ реализация)

Только сигнатуры/докстринги — реализуются позже, отдельным этапом:

```python
class MapKuratorBackend:
    """OCR через mapKurator (open-source pipeline). ПОДКЛЮЧАЕТСЯ ПОЗЖЕ.

    РИСК (§11 спеки): mapKurator обучен на латинице/китайском и плохо читает
    дореформенную кириллицу. До дообучения/алиасов использовать как
    дополнение к sidecar, не замену. Реализует тот же OcrBackend.
    """
    def extract_toponyms(self, image, *, hint_bbox=None) -> list[Toponym]:
        raise NotImplementedError("mapKurator backend подключается на Этапе 3+")

class VisionOcrBackend:
    """OCR через Vision API (Claude/OpenAI). ПОДКЛЮЧАЕТСЯ ПОЗЖЕ.

    Ленивый импорт SDK внутри метода (пакет опционален, как ClaudeSynthesizer).
    Модель/ключ из env (VISION_OCR_MODEL, соответствующий API-ключ).
    """
    def extract_toponyms(self, image, *, hint_bbox=None) -> list[Toponym]:
        raise NotImplementedError("Vision OCR backend подключается на Этапе 3+")
```

### 1.5 Фабрика бэкенда `get_ocr_backend()`

По образцу `get_embedder()` / `get_llm_client()`:

```python
def get_ocr_backend(sidecar: list[dict] | None = None) -> OcrBackend:
    """Выбор OCR-бэкенда по env. Дефолт — OfflineGeojsonBackend.

    OCR_BACKEND=mapkurator → MapKuratorBackend (если готов);
    OCR_BACKEND=vision     → VisionOcrBackend (если ключ есть);
    иначе/ошибка импорта/нет ключа → OfflineGeojsonBackend(sidecar) (fallback).
    """
```

Любой сбой выбора онлайн-бэкенда → возврат `OfflineGeojsonBackend` (graceful),
НЕ исключение. Это гарантирует, что pipeline всегда отрабатывает.

### 1.6 Извлечение изображений из PDF (PyMuPDF)

```python
def extract_map_images(content: bytes) -> list[bytes]:
    """Извлечь растровые изображения карт из PDF-байтов (PyMuPDF).

    Ленивый import fitz (как extract_pdf_text). Для каждой страницы берём
    встроенные изображения (page.get_images) ИЛИ рендер страницы в PNG
    (page.get_pixmap) если встроенных нет. Возвращает список PNG-байтов.
    Пустой PDF / нет изображений → [].
    """
```

```python
def extract_pdf_text_layer(content: bytes) -> str:
    """Слой текста PDF (для эвристического OCR-режима B). Делегирует в
    ingest.ingestion_agent.extract_pdf_text (переиспользование, без дублирования)."""
```

### 1.7 Главный контракт `process_map(...)`

```python
def process_map(
    pdf_content: bytes | None,
    *,
    image: bytes | None = None,
    metadata: dict | None = None,
    sidecar: list[dict] | None = None,
    backend: OcrBackend | None = None,
) -> MapResult:
    """Обработать одну карту: изображение → phash → OCR топонимов → MapResult.

    Один из pdf_content / image обязателен. metadata: {title, year, publisher,
    scale, region, description_text, source_id, hint_bbox}. sidecar — список
    топонимов для OfflineGeojsonBackend (режим A). backend — переопределение
    (по умолчанию get_ocr_backend(sidecar)).

    Поток:
      1. images = extract_map_images(pdf_content) или [image].
         Нет изображений → MapResult с пустым toponyms (status пустой).
      2. primary = images[0] (одна карта = одно ведущее изображение MVP).
      3. image_hash = perceptual_hash(primary)   # phash или fallback (§3)
      4. backend = backend or get_ocr_backend(sidecar)
      5. text_layer = extract_pdf_text_layer(pdf_content) если режим B нужен.
      6. toponyms = backend.extract_toponyms(primary, hint_bbox=...)
      7. Собрать MapResult из metadata + image_hash + toponyms.
    Синхронная функция (CPU/IO ограничено), вызывается из async через
    asyncio.to_thread в записи (см. §4).
    """
```

### 1.8 GeoJSON-вывод `to_geojson(result)`

```python
def to_geojson(result: MapResult) -> dict:
    """MapResult → GeoJSON FeatureCollection (RFC 7946).

    Каждый топоним С координатами → Feature(Point). Топонимы без координат
    в geometry=None (валидный по RFC, поиск по properties.name всё равно
    работает). properties фиксированы: name, year, source_map_id, kind,
    confidence.
    """
```

Формат **Feature** (контракт для frontend Этапа 4 и ES-индексации):

```json
{
  "type": "Feature",
  "geometry": { "type": "Point", "coordinates": [39.7203, 47.2357] },
  "properties": {
    "name": "Черкасскъ",
    "year": 1871,
    "source_map_id": 12,
    "kind": "settlement",
    "confidence": 0.7
  }
}
```

- `coordinates` строго `[lon, lat]` (порядок RFC 7946, НЕ [lat,lon]).
- Топоним без привязки: `"geometry": null`, properties те же.
- `FeatureCollection`: `{"type":"FeatureCollection","features":[...]}`.

### 1.9 Импорты и границы

- `import os`, `from dataclasses import ...`, `from typing import Protocol`.
- `fitz` — ленивый импорт внутри `extract_map_images` (как в `extract_pdf_text`).
- phash — через `ingest.dedup` (см. §3), НЕ дублировать здесь.
- Никаких прямых обращений к БД/ES — `process_map` чистая (testable без сети).
- Файл < 500 строк; если близко — выделить заглушки бэкендов в комментарии.

---

## 2. Дедупликация карт — `backend/ingest/dedup.py` (EDIT)

В `dedup.py` уже есть `url_hash`, `content_simhash`, `doc_fingerprint`,
`hamming_distance`, `is_duplicate`. **phash отсутствует — добавляем.**

### 2.1 Перцептивный хеш изображения `perceptual_hash`

```python
def perceptual_hash(image: bytes) -> str:
    """Перцептивный хеш изображения (hex-строка фикс. ширины).

    Онлайн: imagehash.phash(Pillow.Image) → 64-битный hex (ленивый import).
    Офлайн-fallback (нет Pillow/imagehash): детерминированный
    sha256(image)[:16] — НЕ перцептивный, но стабильный ключ дедупа для
    идентичных байтов. Позволяет pipeline работать без тяжёлых зависимостей.
    """
```

- Ленивый `import imagehash` / `from PIL import Image` **внутри функции**
  (пакеты опциональны; модуль импортируется без них).
- Ширина hex = 16 символов (64 бита) в обоих режимах — совместимо с
  `hamming_distance` (уже работает на hex).

### 2.2 Дедуп карт `is_duplicate_map`

```python
async def is_duplicate_map(
    conn: asyncpg.Connection,
    *,
    image_hash: str,
    year: int | None,
    publisher: str | None,
    scale: str | None,
    phash_threshold: int = MAP_PHASH_THRESHOLD,
) -> int | None:
    """Найти дубль карты в maps. Возвращает maps.id дубля или None.

    Критерий дубля (ЛЮБОЙ):
      A) близкий phash: существует map с hamming_distance(image_hash, m.image_hash)
         <= phash_threshold (для perceptual-режима; в sha-fallback порог 0 = точное).
      B) совпадение метаданных: year И publisher И scale равны (нормализованно).
    """
```

```python
MAP_PHASH_THRESHOLD = 5   # эмпирический порог Хэмминга для phash дублей карт
```

- Порог 5 для perceptual phash (мягче текстового SIMHASH_THRESHOLD=3, т.к.
  сканы карт шумнее). В sha-fallback фактически работает только критерий B
  + точное совпадение image_hash.
- Сравнение phash в Python (читаем `SELECT id, image_hash, year, publisher,
  scale FROM maps`), как simhash-сравнение в `is_duplicate` — таблица карт мала.

### 2.3 Офлайн-поведение

Без Pillow/imagehash дедуп НЕ ломается: `perceptual_hash` отдаёт sha-fallback,
`is_duplicate_map` ловит точные повторы байтов (критерий A с threshold→совпадение)
и повторы метаданных (критерий B). Перцептивная близость (повёрнутый/пережатый
скан) недоступна офлайн — это документированное ограничение, не баг.

---

## 3. Изменение схемы БД — `scripts/init.sql` (EDIT)

`maps` хранит топонимы как `TEXT[]` без координат — для GeoJSON Point нужны
lat/lon. Существующие колонки `maps` НЕ ломаем (продолжаем писать
`settlements/rivers/roads` TEXT[] для обратной совместимости). Добавляем
**новую таблицу** `map_toponyms` (1 карта → N топонимов с координатами).

### 3.1 Новая таблица (идемпотентный CREATE)

```sql
-- ----------------------------------------------------------------------------
-- map_toponyms — топонимы карт с координатами (источник GeoJSON, Этап 3)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS map_toponyms (
    id          BIGSERIAL PRIMARY KEY,
    map_id      BIGINT NOT NULL
                  REFERENCES maps(id) ON DELETE CASCADE,   -- удаление карты чистит топонимы
    name        TEXT   NOT NULL,                            -- топоним (дореформ. орфография ок)
    lon         FLOAT,                                       -- долгота WGS84 (NULL если без привязки)
    lat         FLOAT,                                       -- широта WGS84
    kind        TEXT   NOT NULL DEFAULT 'settlement',        -- settlement|river|road
    confidence  REAL   DEFAULT 0.5
                  CHECK (confidence BETWEEN 0 AND 1)
);

CREATE INDEX IF NOT EXISTS idx_map_toponyms_map_id ON map_toponyms (map_id);
CREATE INDEX IF NOT EXISTS idx_map_toponyms_name   ON map_toponyms (name);
```

### 3.2 Миграция существующей БД (наполнённая база Этапа 2)

`init.sql` применяется только на **пустом** volume (`docker-entrypoint-initdb.d`).
Для уже наполненной базы Lead применяет тот же DDL вручную (идемпотентен):

```bash
# Lead, после set -a && . ./.env && set +a (или внутри compose):
psql "$DATABASE_URL" -f scripts/init.sql        # CREATE TABLE IF NOT EXISTS — безопасно
```

`CREATE TABLE IF NOT EXISTS` + `CREATE INDEX IF NOT EXISTS` идемпотентны: на
свежей базе создают, на существующей — no-op. Отдельный ALTER не нужен, т.к.
добавляем новую таблицу, а не колонки в `maps`.

---

## 4. Запись карты в БД — `backend/ingest/map_writer.py`

Отдельный модуль (НЕ в `map_processor.py`, чтобы тот оставался чистым/testable
без БД). Зеркалит транзакционный стиль `_store_document`.

```python
async def store_map(
    conn: asyncpg.Connection,
    result: MapResult,
) -> dict:
    """Записать MapResult в maps + map_toponyms (одна транзакция).

    1. dup_id = await is_duplicate_map(conn, image_hash=result.image_hash,
                  year=result.year, publisher=result.publisher,
                  scale=result.scale)
       если dup_id is not None → {"status":"duplicate","map_id":dup_id,
                                  "toponym_count":0}.
    2. INSERT INTO maps (image_hash,title,year,publisher,scale,region,
         description_text,rivers,settlements,roads,source_id) RETURNING id.
       rivers/settlements/roads — производные по kind (обратная совместимость).
    3. executemany INSERT INTO map_toponyms (map_id,name,lon,lat,kind,confidence).
    4. return {"status":"ingested","map_id":id,"toponym_count":N}.
    """
```

```python
async def fetch_map_geojson(conn: asyncpg.Connection, map_id: int) -> dict:
    """Собрать GeoJSON FeatureCollection карты из map_toponyms (для /maps API
    Этапа 4 и для проверки записи). Формат Feature — см. §1.8."""
```

- `process_map` синхронна → в `populate_maps.py` оборачивается в
  `asyncio.to_thread(process_map, ...)`, затем `await store_map(...)`.
- Идемпотентность: повтор → `is_duplicate_map` → `status="duplicate"`,
  топонимы не дублируются.

---

## 5. Индексация и поиск топонимов в Elasticsearch — `backend/ingest/map_index.py`

Сейчас ES используется только для health-check (`httpx` GET к
`ELASTICSEARCH_URL`). Клиент — **на `httpx`**, пакет `elasticsearch` НЕ
добавляем (обоснование: нужны лишь create-index + `_bulk` + `_search`, это 3
HTTP-запроса; пакет тянет лишние транзитивы, а проект уже придерживается stdlib/
httpx-минимализма — ср. web-search на urllib).

### 5.1 Имя индекса и маппинг

```python
MAP_TOPONYMS_INDEX = os.getenv("ES_MAP_INDEX", "map_toponyms")
```

Маппинг (fuzzy-поиск по топониму; русский анализатор для нормализации):

```json
{
  "mappings": {
    "properties": {
      "name":          { "type": "text", "analyzer": "russian",
                         "fields": { "raw": { "type": "keyword" } } },
      "map_id":        { "type": "long" },
      "source_map_id": { "type": "long" },
      "year":          { "type": "integer" },
      "kind":          { "type": "keyword" },
      "lon":           { "type": "float" },
      "lat":           { "type": "float" },
      "location":      { "type": "geo_point" },
      "confidence":    { "type": "float" }
    }
  }
}
```

- `name` (text/russian) — fuzzy match; `name.raw` (keyword) — точное.
- `location` (geo_point) заполняется только при наличии lon/lat (для гео-
  запросов Этапа 4); топонимы без привязки шлются без `location`.
- `_id` документа ES = `f"{map_id}:{toponym_id}"` (идемпотентность переиндексации).

### 5.2 Контракты функций

```python
async def ensure_index(client: httpx.AsyncClient, *, base_url: str | None = None) -> bool:
    """Создать индекс MAP_TOPONYMS_INDEX с маппингом §5.1, если его нет.
    PUT /{index} (игнорируем resource_already_exists_exception → idempotent).
    ES недоступен → False (graceful, лог), НЕ исключение."""

async def index_map_toponyms(
    conn: asyncpg.Connection,
    map_id: int,
    *,
    base_url: str | None = None,
) -> int:
    """Прочитать map_toponyms карты из БД и bulk-проиндексировать в ES.
    Использует _bulk API (NDJSON). Возвращает число проиндексированных.
    ES недоступен → 0 (graceful skip с логом)."""

async def search_maps_by_toponym(
    query: str,
    *,
    k: int = 10,
    fuzziness: str = "AUTO",
    base_url: str | None = None,
) -> list[dict]:
    """Fuzzy-поиск карт по топониму. Возвращает список
    [{map_id, source_map_id, name, year, kind, lon, lat, score}] (по score desc).
    ES недоступен → [] (graceful)."""
```

- `base_url` дефолтит в `os.getenv("ELASTICSEARCH_URL", ...)` (как `main.py`).
- DSL поиска: `{"query":{"match":{"name":{"query":query,"fuzziness":fuzziness}}}}`,
  `size=k`. Fuzziness покрывает орфографические варианты (Черкасскъ/Черкасск).
- Каждый внешний вызов в `try/except httpx.HTTPError` → graceful degrade.

### 5.3 Офлайн/деградация ES

ES опционален точно как остальные провайдеры: при недоступности
`ensure_index→False`, `index_map_toponyms→0`, `search_maps_by_toponym→[]`.
Юнит-тесты ES-функций мокают `httpx` (без реального кластера). Полный путь
«индекс → поиск находит карту» проверяется integration-тестом на поднятом ES
(в стеке compose ES уже есть — см. health-check).

---

## 6. Загрузчик карт из источника — `scripts/populate_maps.py`

CLI-скрипт, запускает **Lead** (у субагентов нет Bash). Зеркалит структуру
`scripts/populate.py` (пул через `_pool_kwargs`, idempotent, graceful skip).

### 6.1 Назначение и источник

Нацелен на конкретный источник §4.2: **карты Стрельбицкого 1871** (доступны на
`etomesto.ru`/`retromap.ru`) — это и проверяется в §10 спеки («точность OCR на
нескольких картах Стрельбицкого»). MVP-режим — **локальные seed-файлы** (PDF
карты + sidecar-GeoJSON топонимов), сетевой режим — заглушка с TODO.

```python
SEED_MAPS: list[dict] = [
    # {
    #   "pdf": "data/seed/maps/strelbicki_1871_sheet.pdf",  # локальный PDF карты
    #   "sidecar": "data/seed/maps/strelbicki_1871.geojson", # топонимы+координаты
    #   "metadata": {"title": "Карта Стрельбицкого, лист ...",
    #                "year": 1871, "publisher": "Стрельбицкий И.А.",
    #                "scale": "10 вёрст", "region": "ro",
    #                "hint_bbox": [38.0, 46.0, 42.0, 49.0]},
    # },
]
MAP_SOURCE_URLS: list[str] = [
    # "https://retromap.ru/...",  # сетевой режим: позже, через ingest_url/crawl
]
```

`SEED_MAPS`/`MAP_SOURCE_URLS` пустые/закомментированные с TODO до появления
реальных данных — скрипт корректно отрабатывает на пустых списках (как
`populate.py`). Реальные карты Lead кладёт в `data/seed/maps/`.

### 6.2 Главный поток (idempotent)

```python
async def populate_maps() -> dict:
    """Загрузить seed-карты: process_map → store_map → index_map_toponyms.

    stats = {"maps_ingested","maps_duplicate","maps_failed","toponyms",
             "indexed"}. Для каждого SEED_MAPS:
      1. content = open(pdf,'rb').read() (FileNotFoundError → maps_failed, skip).
      2. sidecar = json.load(geojson)['features']→records, если задан.
      3. result = await to_thread(process_map, content, metadata=..., sidecar=...).
      4. res = await store_map(conn, result); _bump по res['status'].
      5. если ingested: indexed += await index_map_toponyms(conn, res['map_id']).
         (ES недоступен → 0, не падаем.)
    Пул через _pool_kwargs() (как populate.py). Возврат stats.
    """
```

```python
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(populate_maps())
```

### 6.3 Запуск (делает Lead)

```bash
set -a && . ./.env && set +a
POSTGRES_HOST=localhost PYTHONPATH=backend .venv-test/bin/python scripts/populate_maps.py
```

Идемпотентно: повтор → карты `duplicate` (phash/метаданные), топонимы не растут,
переиндексация по стабильному `_id` ES перезаписывает. Дефолтный офлайн OCR →
бесплатно, LLM/Vision-бюджет цел (как Hash-эмбеддинги в `populate_web.py`).

---

## 7. Поток данных (end-to-end)

```
источник карт (Стрельбицкий / retromap / Rumsey)
   │  Lead кладёт PDF + sidecar.geojson в data/seed/maps/
   ▼
populate_maps.py  ──read──►  PDF bytes  +  sidecar records
   ▼
process_map(pdf, metadata, sidecar)            [map_processor.py, sync]
   ├─ extract_map_images (PyMuPDF)  → PNG bytes
   ├─ perceptual_hash (phash / sha-fallback)    [dedup.py]
   └─ get_ocr_backend(sidecar).extract_toponyms
        ├─ OfflineGeojsonBackend режим A: sidecar → Toponym(lon,lat)   ← дефолт
        ├─ режим B: эвристика по тексту PDF → Toponym(lon=lat=None)
        └─ (позже) MapKurator / Vision  → Toponym
   ▼  MapResult(image_hash, metadata, toponyms[])
   ├─ to_geojson(result) → FeatureCollection (Point[lon,lat])  [для Этапа 4/UI]
   ▼
store_map(conn, result)                         [map_writer.py, async tx]
   ├─ is_duplicate_map → dup? → status=duplicate (idempotent)
   ├─ INSERT maps (+ rivers/settlements/roads TEXT[])
   └─ INSERT map_toponyms (name, lon, lat, kind, confidence)
   ▼
index_map_toponyms(conn, map_id)                [map_index.py, httpx → ES]
   └─ ensure_index + _bulk (geo_point + russian analyzer)
   ▼
search_maps_by_toponym("Черкасскъ")  ──fuzzy match──►  карта-источник (map_id, year)
                                                         ▲ КРИТЕРИЙ ГОТОВНОСТИ
```

---

## 8. Fallback / офлайн-поведение (сводка)

| Компонент | Онлайн | Офлайн-fallback | Сбой → |
|-----------|--------|------------------|--------|
| `get_ocr_backend` | mapkurator/vision по env | `OfflineGeojsonBackend(sidecar)` | fallback на офлайн (не исключение) |
| `OfflineGeojsonBackend` | — | режим A sidecar / режим B эвристика | всегда детерминирован |
| `perceptual_hash` | imagehash+Pillow | sha256(image)[:16] | fallback (нет ImportError наружу) |
| `is_duplicate_map` | phash-близость + метаданные | точные байты + метаданные | — |
| `index_map_toponyms` | реальный ES | — | `0`, лог (graceful) |
| `search_maps_by_toponym` | реальный ES | — | `[]`, лог (graceful) |
| `populate_maps` | сетевой источник (TODO) | локальные seed/sidecar | FileNotFound → skip, лог |

Принцип: **модуль импортируется без опциональных пакетов; критерий готовности
достижим полностью офлайн на дефолтном бэкенде + sidecar.**

---

## 9. План тестов

### 9.1 Юнит (без сети/БД) — `tests/test_map_processor_unit.py`

`OCR_BACKEND` снят, Pillow/imagehash могут отсутствовать → офлайн-ветки.

1. **default_backend_is_offline** — `get_ocr_backend()` → `OfflineGeojsonBackend`
   (isinstance / runtime_checkable OcrBackend).
2. **offline_sidecar_mode** — backend с sidecar `[{name,lon,lat,kind}]` →
   `extract_toponyms` возвращает `Toponym` с теми координатами, детерминированно.
3. **offline_heuristic_mode_no_coords** — sidecar=None, текст с топонимами →
   топонимы извлечены, `lon==lat==None` (топоним без привязки допустим).
4. **process_map_from_sidecar** — `process_map(pdf=None, image=b"...",
   metadata={year,publisher,scale}, sidecar=[...])` → `MapResult` с image_hash,
   метаданными, toponyms; settlements/rivers/roads разнесены по kind.
5. **to_geojson_feature_shape** — Feature: `geometry.type=="Point"`,
   `coordinates==[lon,lat]` (порядок!), properties = {name, year, source_map_id,
   kind, confidence}; топоним без координат → `geometry is None`.
6. **to_geojson_feature_collection** — `type=="FeatureCollection"`,
   `len(features)==len(toponyms)`.
7. **unknown_backend_falls_back** — `OCR_BACKEND=mapkurator` (не готов /
   NotImplementedError при импорте выбора) → `get_ocr_backend` отдаёт офлайн,
   не падает.

### 9.2 Юнит phash-дедуп — `tests/test_dedup_phash_unit.py`

8. **perceptual_hash_deterministic** — один и тот же `image` → один hash;
   ширина 16 hex, валидный hex.
9. **perceptual_hash_offline_fallback** — без Pillow (monkeypatch ImportError) →
   sha-fallback, стабилен, `hamming_distance` применим.
10. **hamming_on_phash** — два phash → `hamming_distance` корректен (0 для
    идентичных).

### 9.3 Юнит ES-клиента (мок httpx) — `tests/test_map_index_unit.py`

`httpx` мокается (`MockTransport`/monkeypatch) — без реального ES.

11. **ensure_index_idempotent** — 400 `resource_already_exists` → `True`
    (не исключение).
12. **search_builds_fuzzy_dsl** — `search_maps_by_toponym("Черкасскъ")` шлёт
    `match.name.fuzziness`; парсит hits в `[{map_id,...,score}]`.
13. **es_unavailable_graceful** — httpx бросает `ConnectError` →
    `ensure_index→False`, `search→[]`, `index→0` (нет проброса исключения).

### 9.4 Integration smoke — `tests/test_map_pipeline_smoke.py` (`@pytest.mark.integration`)

Паттерн `test_retrieval_smoke.py`: фикстура `pg_conn`, UUID-маркер в title,
самоочистка в teardown (`DELETE FROM maps WHERE id = ...` → CASCADE чистит
`map_toponyms`). Дефолтный офлайн OCR + sidecar.

14. **store_map_writes_toponyms** — `process_map` (sidecar c известными
    координатами) → `store_map` → в `maps` строка, в `map_toponyms` N строк с
    координатами; `fetch_map_geojson` отдаёт корректную FeatureCollection.
15. **store_map_idempotent** — повторный `store_map` того же MapResult →
    `status=="duplicate"`, число `map_toponyms` не растёт.
16. **search_finds_map_by_toponym** (КРИТЕРИЙ ГОТОВНОСТИ) — после `store_map`
    + `index_map_toponyms`, `search_maps_by_toponym("<топоним из sidecar>")`
    возвращает непустой список, и среди результатов есть `map_id` загруженной
    карты. **Требует поднятого ES** (compose). Если ES в окружении нет — тест
    `pytest.skip` с явным сообщением (не fail), т.к. ES опционален.

### 9.5 Как проверяется критерий готовности

Тест **16** — прямое доказательство: «топоним из карты → GeoJSON (14) →
индексируется (index_map_toponyms) → поиск по топониму находит карту (16)».
На офлайн-стеке без OCR-зависимостей: sidecar даёт топонимы+координаты,
`OfflineGeojsonBackend` детерминирован, ES — единственная внешняя зависимость
этого теста (помечен integration, skip без ES).

---

## 10. Нарезка работ

### Backend-агент (генерирует код против контрактов §1–6)

| Файл | Действие | Содержание |
|------|----------|------------|
| `backend/ingest/map_processor.py` | NEW | `OcrBackend` Protocol, `Toponym`/`MapResult`, `OfflineGeojsonBackend`, заглушки `MapKuratorBackend`/`VisionOcrBackend`, `get_ocr_backend`, `extract_map_images`, `extract_pdf_text_layer`, `process_map`, `to_geojson` |
| `backend/ingest/dedup.py` | EDIT | `perceptual_hash`, `is_duplicate_map`, `MAP_PHASH_THRESHOLD` (НЕ трогать существующие функции) |
| `backend/ingest/map_writer.py` | NEW | `store_map`, `fetch_map_geojson` (транзакция, dedup, map+map_toponyms) |
| `backend/ingest/map_index.py` | NEW | `MAP_TOPONYMS_INDEX`, `ensure_index`, `index_map_toponyms`, `search_maps_by_toponym` (httpx, graceful) |
| `scripts/init.sql` | EDIT | `CREATE TABLE map_toponyms` + индексы (идемпотентно, §3) |
| `scripts/populate_maps.py` | NEW | `populate_maps`, `_pool_kwargs` (reuse), `SEED_MAPS`/`MAP_SOURCE_URLS` пустые с TODO |
| `backend/requirements-optional.txt` | EDIT | `Pillow`, `imagehash` (опциональные, как openai/crawl4ai) |
| `tests/fixtures/strelbicki_sample.geojson` | NEW | sidecar-фикстура: 3–5 топонимов Стрельбицкого с координатами (для тестов 2/4/14/16) |

Зеркалить паттерны: `get_embedder()`→`get_ocr_backend()`, `extract_pdf_text`→
`extract_map_images`, `_store_document`→`store_map`, `populate.py`→`populate_maps.py`.

### Tester-агент (тесты против тех же контрактов)

| Файл | Действие | Покрытие |
|------|----------|----------|
| `tests/test_map_processor_unit.py` | NEW | §9.1 (1–7) |
| `tests/test_dedup_phash_unit.py` | NEW | §9.2 (8–10) |
| `tests/test_map_index_unit.py` | NEW | §9.3 (11–13), httpx-мок |
| `tests/test_map_pipeline_smoke.py` | NEW | §9.4 (14–16), `@pytest.mark.integration`, самоочистка, ES-skip |

Async-фикстуры → `@pytest_asyncio.fixture`; async-тесты → `@pytest.mark.asyncio`
(strict-режим). Юниты зелёные при `pytest -m "not integration"` без сети/БД.

### Lead (всё, что требует Bash/сети/живого стека)

- Применить `scripts/init.sql` к наполненной базе (`map_toponyms`).
- `docker compose up` (ES для теста 16), `pytest`, `populate_maps.py`.
- Положить реальные карты Стрельбицкого + sidecar в `data/seed/maps/`.

---

## 11. Открытые вопросы / риски

1. **Кириллический OCR (§11 спеки)** — mapKurator обучен на латинице/китайском,
   дореформенную кириллицу (Черкасскъ, ять/фита) читает плохо. **Решение
   Этапа 3**: дефолт — sidecar (ручные/фикстурные координаты) + эвристика;
   mapKurator/Vision — заглушки, подключаются после дообучения/алиасов. Критерий
   готовности это НЕ блокирует.
2. **Алиасы топонимов (§11)** — советские переименования (Черкасскъ→Старочеркасская)
   ломают поиск. ES fuzziness частично сглаживает орфографию, но НЕ
   семантические переименования. Газеттер алиасов — отдельная задача (Этап 3+/4);
   на Этапе 3 фиксируем как риск, не реализуем.
3. **Гео-привязка (`hint_bbox`)** — точный перевод пиксель→WGS84 требует
   контрольных точек (метод характерных объектов, Шайтура 2026). MVP: координаты
   берём из sidecar (уже привязаны), не вычисляем. Полная привязка — позже.
4. **Пакет `elasticsearch` vs httpx** — выбран httpx (3 HTTP-запроса, минимализм).
   Если ES-DSL разрастётся (агрегации/гео-запросы Этапа 4) — пересмотреть и
   добавить `elasticsearch` в requirements-optional. **Развилка для Lead.**
5. **Pillow/imagehash как опциональные** — без них phash деградирует в sha
   (только точные дубли байтов, не перцептивные). Достаточно для критерия
   готовности; перцептивный дедуп пережатых сканов требует пакетов. **Развилка:**
   делать ли Pillow обязательным (основной requirements)?
6. **Несколько изображений на странице** — MVP берёт `images[0]` (одна карта =
   один лист). Многолистовые PDF/атласы — позже (цикл по images с отдельными
   `MapResult`). Фиксируем как ограничение.
7. **Источник карт** — нацелен на Стрельбицкого (etomesto/retromap). Доступность
   и лицензия retromap.ru/Rumsey для пакетной загрузки не проверены (§11:
   «David Rumsey — проверить наличие русских карт»). **Развилка для Lead** до
   сетевого режима `populate_maps`.
```
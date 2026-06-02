-- ============================================================================
-- Донской Архивариус — инициализация схемы PostgreSQL 16 + pgvector
-- Применяется автоматически контейнером postgres через
-- /docker-entrypoint-initdb.d при первом старте (пустой volume).
-- DDL-решения согласованы с architect (Этап 0).
-- ============================================================================

-- Расширение pgvector должно быть создано ДО таблиц, использующих тип vector.
CREATE EXTENSION IF NOT EXISTS vector;

-- ----------------------------------------------------------------------------
-- documents — первичные документы-источники (страницы, статьи, карты-источники)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id              BIGSERIAL PRIMARY KEY,
    url_hash        TEXT        NOT NULL UNIQUE,           -- sha256 нормализованного URL
    doc_fingerprint TEXT        NOT NULL UNIQUE,           -- хеш/отпечаток контента
    source_type     TEXT,                                  -- тип источника (архив, статья, карта)
    source_weight   REAL        NOT NULL DEFAULT 1.0,      -- вес достоверности источника
    date_published  DATE,                                  -- дата публикации документа
    first_seen      TIMESTAMPTZ NOT NULL DEFAULT now(),    -- когда впервые обнаружен
    chunk_count     INTEGER     NOT NULL DEFAULT 0         -- число чанков документа
);

-- ----------------------------------------------------------------------------
-- chunks — фрагменты текста с эмбеддингами и историко-географической разметкой
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chunks (
    id                BIGSERIAL PRIMARY KEY,
    doc_id            BIGINT       NOT NULL
                        REFERENCES documents(id) ON DELETE CASCADE,  -- удаление документа удаляет чанки
    text              TEXT         NOT NULL,
    embedding         vector(1536) NOT NULL,                          -- эмбеддинг чанка (1536)
    period_start      INTEGER,                                        -- начало исторического периода (год)
    period_end        INTEGER,                                        -- конец исторического периода (год)
    confidence_score  REAL         DEFAULT 0.5
                        CHECK (confidence_score BETWEEN 0 AND 1),     -- уверенность извлечения
    location_mentions TEXT[]       NOT NULL DEFAULT '{}',             -- упомянутые локации
    culture_mentions  TEXT[]       NOT NULL DEFAULT '{}',             -- упомянутые культуры/народы
    conflicts_with    TEXT[]       NOT NULL DEFAULT '{}',             -- id чанков, с которыми конфликтует
    conflict_type     TEXT,                                           -- тип конфликта
    resolution        TEXT,                                           -- как разрешён конфликт
    source_weight     REAL,                                           -- денормализация веса документа (синхр. при ingest)
    -- период должен быть корректным интервалом
    CONSTRAINT chk_chunks_period CHECK (
        period_end IS NULL OR period_start IS NULL OR period_end >= period_start
    )
);

-- HNSW-индекс для приближённого косинусного поиска по эмбеддингам.
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Индекс на FK для быстрого join'а и каскадных операций.
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);

-- btree-индексы на границы периода для временной фильтрации.
CREATE INDEX IF NOT EXISTS idx_chunks_period_start ON chunks (period_start);
CREATE INDEX IF NOT EXISTS idx_chunks_period_end   ON chunks (period_end);

-- GIN-индексы на массивы для поиска по упоминаниям.
CREATE INDEX IF NOT EXISTS idx_chunks_location_mentions
    ON chunks USING gin (location_mentions);
CREATE INDEX IF NOT EXISTS idx_chunks_culture_mentions
    ON chunks USING gin (culture_mentions);

-- ----------------------------------------------------------------------------
-- maps — исторические карты с извлечёнными географическими объектами
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS maps (
    id               BIGSERIAL PRIMARY KEY,
    image_hash       TEXT,                                  -- хеш изображения карты
    title            TEXT,
    year             INTEGER,                               -- год карты
    publisher        TEXT,
    scale            TEXT,
    region           TEXT,
    description_text TEXT,
    rivers           TEXT[] NOT NULL DEFAULT '{}',          -- реки на карте
    settlements      TEXT[] NOT NULL DEFAULT '{}',          -- поселения на карте
    roads            TEXT[] NOT NULL DEFAULT '{}',          -- дороги на карте
    source_id        BIGINT
                        REFERENCES documents(id) ON DELETE SET NULL  -- nullable мягкая привязка к источнику
);

-- btree-индекс на год карты для временной фильтрации.
CREATE INDEX IF NOT EXISTS idx_maps_year ON maps (year);

-- ----------------------------------------------------------------------------
-- map_toponyms — топонимы карт с координатами (источник GeoJSON, Этап 3)
-- 1 карта → N топонимов; колонки maps.settlements/rivers/roads TEXT[] остаются
-- для обратной совместимости. Идемпотентно: CREATE/INDEX IF NOT EXISTS.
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

-- ----------------------------------------------------------------------------
-- known_settlements — справочник известных поселений с координатами и периодом
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS known_settlements (
    id              BIGSERIAL PRIMARY KEY,
    name            TEXT    NOT NULL,
    lat             FLOAT   NOT NULL,                       -- широта (PostGIS отложен)
    lon             FLOAT   NOT NULL,                       -- долгота
    period_start    INTEGER,
    period_end      INTEGER,
    culture         TEXT,
    settlement_type TEXT,
    source_ids      TEXT[]  NOT NULL DEFAULT '{}',          -- мягкие ссылки на источники (целостность в приложении)
    confidence      REAL    DEFAULT 0.5
                        CHECK (confidence BETWEEN 0 AND 1),
    CONSTRAINT chk_settlements_period CHECK (
        period_end IS NULL OR period_start IS NULL OR period_end >= period_start
    )
);

-- btree-индексы на границы периода.
CREATE INDEX IF NOT EXISTS idx_settlements_period_start
    ON known_settlements (period_start);
CREATE INDEX IF NOT EXISTS idx_settlements_period_end
    ON known_settlements (period_end);

-- GIN-индекс на массив мягких ссылок.
CREATE INDEX IF NOT EXISTS idx_settlements_source_ids
    ON known_settlements USING gin (source_ids);

-- ----------------------------------------------------------------------------
-- seen_documents — журнал дедупликации (обнаруженные документы и их отпечатки)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS seen_documents (
    id              BIGSERIAL PRIMARY KEY,
    url_hash        TEXT        NOT NULL UNIQUE,           -- sha256 нормализованного URL
    doc_fingerprint TEXT        NOT NULL,                  -- отпечаток контента
    content_simhash TEXT,                                  -- simhash как TEXT (hamming-distance в коде)
    first_seen      TIMESTAMPTZ NOT NULL DEFAULT now(),
    source_type     TEXT,
    chunk_count     INTEGER     NOT NULL DEFAULT 0
);

-- Индекс на отпечаток контента для проверки дублей.
CREATE INDEX IF NOT EXISTS idx_seen_doc_fingerprint
    ON seen_documents (doc_fingerprint);

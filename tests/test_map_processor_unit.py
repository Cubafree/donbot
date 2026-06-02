"""Юнит-тесты обработки карт backend/ingest/map_processor.py (Этап 3, §9.1).

Чистая детерминированная логика без сети/БД/ES и без тяжёлых OCR-пакетов:
проверяется выбор дефолтного офлайн-бэкенда, режимы OfflineGeojsonBackend
(sidecar/эвристика), сборка MapResult из process_map и формат GeoJSON
(порядок [lon,lat], geometry=None без привязки). Кейсы 1–7 из §9.1.

Тесты не требуют установленных Pillow/imagehash и не выставляют OCR_BACKEND
(кроме кейса 7, который проверяет graceful fallback на неизвестном бэкенде).
"""

import pytest

from ingest.map_processor import (
    MapResult,
    OcrBackend,
    OfflineGeojsonBackend,
    Toponym,
    get_ocr_backend,
    process_map,
    to_geojson,
)


# ---------------------------------------------------------------------------
# Хелперы фикстурных данных (без сети — встроенные образцы)
# ---------------------------------------------------------------------------
def _sidecar_records() -> list[dict]:
    """Минимальный sidecar: 2 поселения с координатами + 1 река."""
    return [
        {"name": "Черкасскъ", "lon": 39.7203, "lat": 47.2357,
         "kind": "settlement", "confidence": 0.7},
        {"name": "Аксай", "lon": 39.8667, "lat": 47.2667,
         "kind": "settlement", "confidence": 0.6},
        {"name": "Донъ", "lon": 39.7000, "lat": 47.2000,
         "kind": "river", "confidence": 0.5},
    ]


# ---------------------------------------------------------------------------
# Кейс 1 — дефолтный бэкенд офлайн
# ---------------------------------------------------------------------------
def test_default_backend_is_offline(monkeypatch):
    """get_ocr_backend() без OCR_BACKEND → OfflineGeojsonBackend (OcrBackend)."""
    monkeypatch.delenv("OCR_BACKEND", raising=False)
    backend = get_ocr_backend()
    assert isinstance(backend, OfflineGeojsonBackend)
    # runtime_checkable Protocol: бэкенд соответствует контракту OcrBackend.
    assert isinstance(backend, OcrBackend)


# ---------------------------------------------------------------------------
# Кейс 2 — режим sidecar возвращает заданные координаты детерминированно
# ---------------------------------------------------------------------------
def test_offline_sidecar_mode():
    """Sidecar → extract_toponyms отдаёт Toponym с теми же координатами, стабильно."""
    backend = OfflineGeojsonBackend(sidecar=_sidecar_records())
    first = backend.extract_toponyms(b"png-bytes")
    second = backend.extract_toponyms(b"png-bytes")

    assert len(first) == 3
    assert all(isinstance(t, Toponym) for t in first)

    cherkassk = next(t for t in first if t.name == "Черкасскъ")
    assert cherkassk.lon == pytest.approx(39.7203)
    assert cherkassk.lat == pytest.approx(47.2357)
    assert cherkassk.kind == "settlement"

    # Детерминированность: повторный вызов даёт те же имена/координаты.
    assert [(t.name, t.lon, t.lat) for t in first] == [
        (t.name, t.lon, t.lat) for t in second
    ]


# ---------------------------------------------------------------------------
# Кейс 3 — эвристический режим: топонимы без координат допустимы
# ---------------------------------------------------------------------------
def test_offline_heuristic_mode_no_coords():
    """sidecar=None → эвристика извлекает топонимы, lon==lat==None."""
    # Текст со слоя PDF передаётся в конструктор (как делает process_map через
    # get_ocr_backend(..., text_layer=...)); эвристика ищет похожие на топонимы
    # токены в text_layer, аргумент image для офлайн-эвристики не используется.
    text = "Карта области: Черкасскъ, Аксай и Новочеркасскъ на берегу Дона."
    backend = OfflineGeojsonBackend(sidecar=None, text_layer=text)
    toponyms = backend.extract_toponyms(b"")

    assert toponyms, "Эвристика не извлекла ни одного топонима"
    assert all(isinstance(t, Toponym) for t in toponyms)
    # Без привязки координаты отсутствуют — топоним всё равно валиден.
    for t in toponyms:
        assert t.lon is None
        assert t.lat is None


# ---------------------------------------------------------------------------
# Кейс 4 — process_map собирает MapResult из sidecar + метаданных
# ---------------------------------------------------------------------------
def test_process_map_from_sidecar():
    """process_map(image, metadata, sidecar) → MapResult с phash, метой, топонимами."""
    result = process_map(
        None,
        image=b"fake-png-bytes",
        metadata={
            "title": "Карта Стрельбицкого, лист X",
            "year": 1871,
            "publisher": "Стрельбицкий И.А.",
            "scale": "10 вёрст",
            "region": "ro",
        },
        sidecar=_sidecar_records(),
    )

    assert isinstance(result, MapResult)
    # image_hash проставлен (phash или sha-fallback — непустая hex-строка).
    assert result.image_hash
    assert result.year == 1871
    assert result.publisher == "Стрельбицкий И.А."
    assert result.scale == "10 вёрст"
    assert len(result.toponyms) == 3

    # Производные по kind разнесены корректно.
    settlements = [t.name for t in result.toponyms if t.kind == "settlement"]
    rivers = [t.name for t in result.toponyms if t.kind == "river"]
    assert "Черкасскъ" in settlements
    assert "Аксай" in settlements
    assert "Донъ" in rivers


# ---------------------------------------------------------------------------
# Кейс 5 — форма Feature: порядок [lon,lat], geometry=None без координат
# ---------------------------------------------------------------------------
def test_to_geojson_feature_shape():
    """Feature: Point, coordinates==[lon,lat] (порядок!), фиксированные properties.

    Топоним без координат → geometry is None (валидно по RFC 7946).
    """
    result = MapResult(
        image_hash="0123456789abcdef",
        year=1871,
        source_id=12,
        toponyms=[
            Toponym(name="Черкасскъ", lon=39.7203, lat=47.2357,
                    kind="settlement", confidence=0.7),
            Toponym(name="Безымянное", lon=None, lat=None,
                    kind="settlement", confidence=0.4),
        ],
    )
    fc = to_geojson(result)
    features = fc["features"]

    # Привязанный топоним → Point с правильным порядком координат.
    pinned = features[0]
    assert pinned["type"] == "Feature"
    assert pinned["geometry"]["type"] == "Point"
    # Строго [lon, lat], НЕ [lat, lon].
    assert pinned["geometry"]["coordinates"] == [pytest.approx(39.7203),
                                                 pytest.approx(47.2357)]
    props = pinned["properties"]
    assert set(props.keys()) == {
        "name", "year", "source_map_id", "kind", "confidence",
    }
    assert props["name"] == "Черкасскъ"
    assert props["year"] == 1871
    assert props["kind"] == "settlement"
    assert props["confidence"] == pytest.approx(0.7)

    # Топоним без координат → geometry is None, properties те же ключи.
    unpinned = features[1]
    assert unpinned["geometry"] is None
    assert set(unpinned["properties"].keys()) == {
        "name", "year", "source_map_id", "kind", "confidence",
    }


# ---------------------------------------------------------------------------
# Кейс 6 — FeatureCollection: тип и число features
# ---------------------------------------------------------------------------
def test_to_geojson_feature_collection():
    """to_geojson → FeatureCollection, len(features)==len(toponyms)."""
    result = process_map(
        None,
        image=b"fake-png-bytes",
        metadata={"year": 1871},
        sidecar=_sidecar_records(),
    )
    fc = to_geojson(result)
    assert fc["type"] == "FeatureCollection"
    assert isinstance(fc["features"], list)
    assert len(fc["features"]) == len(result.toponyms) == 3


# ---------------------------------------------------------------------------
# Кейс 7 — неизвестный/неготовый онлайн-бэкенд → graceful офлайн-fallback
# ---------------------------------------------------------------------------
def test_unknown_backend_falls_back(monkeypatch):
    """OCR_BACKEND=mapkurator (не готов) → get_ocr_backend отдаёт офлайн, не падает."""
    monkeypatch.setenv("OCR_BACKEND", "mapkurator")
    backend = get_ocr_backend(sidecar=_sidecar_records())
    # Никакого исключения: возвращён рабочий офлайн-бэкенд.
    assert isinstance(backend, OfflineGeojsonBackend)
    # И он сразу функционален (sidecar прокинут).
    toponyms = backend.extract_toponyms(b"png-bytes")
    assert len(toponyms) == 3

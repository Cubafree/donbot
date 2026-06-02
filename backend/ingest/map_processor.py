"""Обработка исторических карт (Этап 3).

Извлечение изображений карт из PDF (PyMuPDF) → перцептивный хеш →
pluggable OCR-каркас (OcrBackend Protocol) для извлечения топонимов →
GeoJSON FeatureCollection.

Дефолтный бэкенд офлайн и детерминирован (OfflineGeojsonBackend): режим A
читает заранее распарсенный sidecar со списком топонимов и координат, режим B
эвристически извлекает топонимы из текстового слоя PDF (координаты None).
Подключаемые позже бэкенды (MapKuratorBackend / VisionOcrBackend) — заглушки.

Принцип fallback (как get_embedder / get_llm_client / web-search): онлайн-бэкенд
при наличии env/пакета, иначе детерминированный офлайн-режим. Любой сбой выбора
онлайн-бэкенда → офлайн (НЕ исключение). Модуль импортируется без опциональных
пакетов: fitz/imagehash подгружаются лениво внутри функций.

Модуль ЧИСТЫЙ — без обращений к БД/ES (запись в БД — ingest.map_writer,
индексация — ingest.map_index). process_map синхронна; из async вызывается
через asyncio.to_thread (см. scripts/populate_maps.py).
"""

import os
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ingest.dedup import perceptual_hash

# Минимальная длина токена-кандидата в топонимы (эвристика режима B).
_HEURISTIC_MIN_TOKEN_LEN = 4
# Якорные топонимы донского/ростовского региона для эвристики режима B.
# Зеркалит подход _REGION_ANCHORS_* из scripts/populate_web.py.
_REGION_TOPONYM_ANCHORS = (
    "черкасск", "черкасскъ", "ростов", "ростовъ", "нахичеван", "азов", "азовъ",
    "таганрог", "таганрогъ", "новочеркасск", "старочеркасск", "дон",
)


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


# ---------------------------------------------------------------------------
# Офлайн-бэкенд по умолчанию
# ---------------------------------------------------------------------------
class OfflineGeojsonBackend:
    """Офлайн OCR-бэкенд по умолчанию (детерминированный).

    Режим A (sidecar): рядом с источником лежит распарсенный список топонимов с
    координатами — читается напрямую, OCR не выполняется. Основной офлайн-путь,
    которым достигается критерий готовности без OCR-зависимостей.
    Режим B (эвристика): если sidecar отсутствует, простой текстовый экстрактор
    по слою текста PDF находит токены, похожие на топонимы; координаты None
    (топоним без привязки всё равно индексируется по имени).
    """

    def __init__(
        self,
        sidecar: list[dict] | None = None,
        *,
        text_layer: str | None = None,
    ) -> None:
        # sidecar — список записей {name, lon?, lat?, kind?, confidence?}.
        self._sidecar = sidecar
        # text_layer — слой текста PDF для режима B (process_map передаёт сюда).
        self._text_layer = text_layer

    def extract_toponyms(
        self,
        image: bytes,
        *,
        hint_bbox: tuple[float, float, float, float] | None = None,
    ) -> list[Toponym]:
        if self._sidecar is not None:
            return [self._toponym_from_record(r) for r in self._sidecar]
        return self._heuristic_from_image(image, hint_bbox)

    @staticmethod
    def _toponym_from_record(record: dict) -> Toponym:
        """Запись sidecar → Toponym (валидация на границе, разумные дефолты)."""
        name = str(record.get("name", "")).strip()
        lon = record.get("lon")
        lat = record.get("lat")
        kind = str(record.get("kind") or "settlement")
        try:
            confidence = float(record.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        return Toponym(
            name=name,
            lon=float(lon) if lon is not None else None,
            lat=float(lat) if lat is not None else None,
            kind=kind,
            confidence=max(0.0, min(1.0, confidence)),
        )

    def _heuristic_from_image(
        self,
        image: bytes,
        hint_bbox: tuple[float, float, float, float] | None,
    ) -> list[Toponym]:
        """Режим B: эвристика по тексту PDF (изображение тут не OCR-ится).

        В офлайне работаем по слою текста (передан в text_layer). Топонимы —
        токены, совпавшие с якорными топонимами региона. Координаты None:
        привязка не вычисляется офлайн (риск §11 спеки — гео-привязка позже).
        """
        text = self._text_layer or ""
        if not text:
            return []
        low = text.lower()
        seen: set[str] = set()
        result: list[Toponym] = []
        # Токенизация по словам; сверяемся с якорями (подстрочное вхождение).
        import re

        for raw in re.findall(r"[А-Яа-яЁёA-Za-zІіѢѣ]+", text):
            if len(raw) < _HEURISTIC_MIN_TOKEN_LEN:
                continue
            token_low = raw.lower()
            key = token_low
            if key in seen:
                continue
            if any(anchor in token_low or token_low in anchor
                   for anchor in _REGION_TOPONYM_ANCHORS):
                seen.add(key)
                # Координаты не вычисляем (None) — топоним индексируется по имени.
                result.append(Toponym(name=raw, lon=None, lat=None,
                                      kind="settlement", confidence=0.3))
        return result


# ---------------------------------------------------------------------------
# Заглушки подключаемых бэкендов (контракт, НЕ реализация)
# ---------------------------------------------------------------------------
class MapKuratorBackend:
    """OCR через mapKurator (open-source pipeline). ПОДКЛЮЧАЕТСЯ ПОЗЖЕ.

    РИСК (§11 спеки): mapKurator обучен на латинице/китайском и плохо читает
    дореформенную кириллицу. До дообучения/алиасов использовать как дополнение
    к sidecar, не замену. Реализует тот же OcrBackend.

    Пока не готов — __init__ падает NotImplementedError; get_ocr_backend ловит
    это и graceful'но деградирует в офлайн (принцип fallback проекта). Когда
    бэкенд реализуют — убрать raise из __init__.
    """

    def __init__(self) -> None:
        raise NotImplementedError("mapKurator backend подключается на Этапе 3+")

    def extract_toponyms(
        self,
        image: bytes,
        *,
        hint_bbox: tuple[float, float, float, float] | None = None,
    ) -> list[Toponym]:
        raise NotImplementedError("mapKurator backend подключается на Этапе 3+")


class VisionOcrBackend:
    """OCR через Vision API (Claude/OpenAI). ПОДКЛЮЧАЕТСЯ ПОЗЖЕ.

    Ленивый импорт SDK внутри метода (пакет опционален, как ClaudeSynthesizer).
    Модель/ключ из env (VISION_OCR_MODEL, соответствующий API-ключ).

    Пока не готов — __init__ падает NotImplementedError; get_ocr_backend ловит
    это и graceful'но деградирует в офлайн. Когда бэкенд реализуют — убрать raise.
    """

    def __init__(self) -> None:
        raise NotImplementedError("Vision OCR backend подключается на Этапе 3+")

    def extract_toponyms(
        self,
        image: bytes,
        *,
        hint_bbox: tuple[float, float, float, float] | None = None,
    ) -> list[Toponym]:
        raise NotImplementedError("Vision OCR backend подключается на Этапе 3+")


def get_ocr_backend(
    sidecar: list[dict] | None = None,
    *,
    text_layer: str | None = None,
) -> OcrBackend:
    """Выбор OCR-бэкенда по env. Дефолт — OfflineGeojsonBackend.

    OCR_BACKEND=mapkurator → MapKuratorBackend (если готов);
    OCR_BACKEND=vision     → VisionOcrBackend (если ключ есть);
    иначе/ошибка/нет ключа → OfflineGeojsonBackend(sidecar) (fallback).

    Любой сбой выбора онлайн-бэкенда → офлайн (graceful), НЕ исключение —
    pipeline всегда отрабатывает.
    """
    choice = (os.getenv("OCR_BACKEND") or "").strip().lower()
    try:
        if choice == "mapkurator":
            return MapKuratorBackend()
        if choice == "vision":
            return VisionOcrBackend()
    except Exception:  # noqa: BLE001 — любой сбой инициализации → офлайн-fallback
        pass
    return OfflineGeojsonBackend(sidecar, text_layer=text_layer)


# ---------------------------------------------------------------------------
# Извлечение изображений и текста из PDF
# ---------------------------------------------------------------------------
def extract_map_images(content: bytes) -> list[bytes]:
    """Извлечь растровые изображения карт из PDF-байтов (PyMuPDF).

    Ленивый import fitz (как extract_pdf_text). Для каждой страницы берём
    встроенные изображения (page.get_images) ИЛИ рендер страницы в PNG
    (page.get_pixmap) если встроенных нет. Возвращает список PNG-байтов.
    Пустой PDF / нет изображений → [].
    """
    import fitz  # PyMuPDF; ленивый импорт как в extract_pdf_text

    images: list[bytes] = []
    with fitz.open(stream=content, filetype="pdf") as doc:
        for page in doc:
            embedded = page.get_images(full=True)
            if embedded:
                # Встроенные растры: извлекаем как PNG через Pixmap.
                for img in embedded:
                    xref = img[0]
                    try:
                        pix = fitz.Pixmap(doc, xref)
                        # CMYK/alpha → приводим к RGB перед PNG.
                        if pix.n - pix.alpha >= 4:
                            pix = fitz.Pixmap(fitz.csRGB, pix)
                        images.append(pix.tobytes("png"))
                    except Exception:  # noqa: BLE001 — битый растр → пропуск
                        continue
            else:
                # Нет встроенных — рендерим страницу целиком в PNG.
                try:
                    pix = page.get_pixmap()
                    images.append(pix.tobytes("png"))
                except Exception:  # noqa: BLE001 — сбой рендера → пропуск страницы
                    continue
    return images


def extract_pdf_text_layer(content: bytes) -> str:
    """Слой текста PDF (для эвристического OCR-режима B).

    Делегирует в agents.ingestion_agent.extract_pdf_text (переиспользование,
    без дублирования логики PyMuPDF).
    """
    from agents.ingestion_agent import extract_pdf_text

    return extract_pdf_text(content)


# ---------------------------------------------------------------------------
# Главный контракт
# ---------------------------------------------------------------------------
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

    Поток: extract_map_images(pdf) или [image] → primary=images[0] →
    perceptual_hash → backend → extract_toponyms → MapResult. Нет изображений →
    MapResult с пустым toponyms.

    Синхронная функция (CPU/IO ограничено), вызывается из async через
    asyncio.to_thread в записи (см. map_writer / populate_maps).
    """
    if pdf_content is None and image is None:
        raise ValueError("process_map: нужен один из pdf_content / image")

    meta = metadata or {}
    hint_bbox = meta.get("hint_bbox")

    # 1) Изображения карты.
    if pdf_content is not None:
        images = extract_map_images(pdf_content)
    else:
        images = [image] if image is not None else []

    # Текстовый слой PDF нужен только эвристике режима B (sidecar отсутствует).
    text_layer: str | None = None
    if sidecar is None and pdf_content is not None:
        try:
            text_layer = extract_pdf_text_layer(pdf_content)
        except Exception:  # noqa: BLE001 — нет текста/сбой → эвристика без текста
            text_layer = None

    # Нет изображений — MapResult без топонимов (phash по пустым байтам стабилен).
    if not images:
        return _build_result(meta, image_hash=perceptual_hash(b""), toponyms=[])

    primary = images[0]  # одна карта = одно ведущее изображение (MVP)
    image_hash = perceptual_hash(primary)

    backend = backend or get_ocr_backend(sidecar, text_layer=text_layer)
    toponyms = backend.extract_toponyms(primary, hint_bbox=hint_bbox)

    return _build_result(meta, image_hash=image_hash, toponyms=toponyms)


def _build_result(
    meta: dict,
    *,
    image_hash: str,
    toponyms: list[Toponym],
) -> MapResult:
    """Собрать MapResult из metadata + image_hash + toponyms."""
    return MapResult(
        image_hash=image_hash,
        title=meta.get("title"),
        year=meta.get("year"),
        publisher=meta.get("publisher"),
        scale=meta.get("scale"),
        region=meta.get("region"),
        description_text=meta.get("description_text"),
        toponyms=list(toponyms),
        source_id=meta.get("source_id"),
    )


# ---------------------------------------------------------------------------
# GeoJSON-вывод
# ---------------------------------------------------------------------------
def to_geojson(result: MapResult) -> dict:
    """MapResult → GeoJSON FeatureCollection (RFC 7946).

    Каждый топоним С координатами → Feature(Point) с coordinates [lon, lat]
    (порядок RFC 7946). Топоним без координат → geometry=None (валиден по RFC,
    поиск по properties.name всё равно работает). properties фиксированы:
    name, year, source_map_id, kind, confidence.
    """
    features: list[dict] = []
    for top in result.toponyms:
        if top.lon is not None and top.lat is not None:
            geometry: dict | None = {
                "type": "Point",
                # RFC 7946: строго [долгота, широта].
                "coordinates": [top.lon, top.lat],
            }
        else:
            geometry = None
        features.append(
            {
                "type": "Feature",
                "geometry": geometry,
                "properties": {
                    "name": top.name,
                    "year": result.year,
                    "source_map_id": result.source_id,
                    "kind": top.kind,
                    "confidence": top.confidence,
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}

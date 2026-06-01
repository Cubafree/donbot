"""Confidence Agent (Этап 2, спек §3.3–3.4) — оценка достоверности источника.

Считает confidence_score чанка по двум факторам:
  1. вес типа источника по иерархии §3.4 (полевой отчёт 1.0 … форум 0.1);
  2. модификатор давности публикации (свежие академические работы чуть надёжнее
     — современные методы; очень старые — лёгкий штраф).

Чистая детерминированная логика (без сети/LLM) — тестируется офлайн. Опционально
apply_confidence() записывает confidence_score и source_weight в chunks для всех
чанков документа (вызывается после ingestion).
"""

import datetime as _dt

import asyncpg

# Иерархия весов источников (спек §3.4). Ключи — нормализованные source_type.
SOURCE_WEIGHTS: dict[str, float] = {
    "field_report": 1.0,    # Полевые археологические отчёты
    "peer_reviewed": 0.9,   # Рецензируемые статьи (РАН, ЮНЦ)
    "monograph": 0.8,       # Академические монографии
    "dissertation": 0.6,    # Диссертации
    "popular_book": 0.5,    # Популярные исторические книги
    "wiki": 0.3,            # Википедия, краеведческие сайты
    "forum": 0.1,           # Форумы, блоги
}

# Вес по умолчанию для неизвестного/незаданного типа (нейтральная середина).
DEFAULT_WEIGHT = 0.5


def weight_for_source_type(source_type: str | None) -> float:
    """Вес источника по §3.4; неизвестный/None → DEFAULT_WEIGHT."""
    if not source_type:
        return DEFAULT_WEIGHT
    return SOURCE_WEIGHTS.get(source_type.strip().lower(), DEFAULT_WEIGHT)


def recency_modifier(
    date_published: _dt.date | None, *, now: _dt.date | None = None
) -> float:
    """Множитель давности публикации в [0.95, 1.05].

    Свежие работы (≤10 лет) опираются на современные методы атрибуции — лёгкий
    буст; очень старые (>60 лет) — лёгкий штраф. None/будущая дата → 1.0
    (нейтрально). Возвращается множитель, а не итог: confidence считается отдельно.
    """
    if date_published is None:
        return 1.0
    today = now or _dt.date.today()
    years = (today - date_published).days / 365.25
    if years < 0:
        return 1.0  # дата в будущем — данные подозрительны, не поощряем
    if years <= 10:
        return 1.05
    if years <= 30:
        return 1.0
    if years <= 60:
        return 0.97
    return 0.95


def compute_confidence(
    source_type: str | None,
    date_published: _dt.date | None = None,
    *,
    now: _dt.date | None = None,
) -> float:
    """Итоговый confidence_score = clamp(вес × модификатор давности) в [0,1]."""
    weight = weight_for_source_type(source_type)
    score = weight * recency_modifier(date_published, now=now)
    return max(0.0, min(1.0, round(score, 4)))


async def apply_confidence(
    conn: asyncpg.Connection,
    doc_id: int,
    *,
    source_type: str | None = None,
    date_published: _dt.date | None = None,
) -> dict:
    """Проставить confidence_score и source_weight всем чанкам документа.

    Если source_type/date_published не заданы — берутся из documents. Возвращает
    {doc_id, confidence, source_weight, updated} (updated — число чанков).
    """
    if source_type is None or date_published is None:
        row = await conn.fetchrow(
            "SELECT source_type, date_published FROM documents WHERE id = $1",
            doc_id,
        )
        if row is None:
            raise ValueError(f"document {doc_id} not found")
        source_type = source_type if source_type is not None else row["source_type"]
        if date_published is None:
            date_published = row["date_published"]

    weight = weight_for_source_type(source_type)
    confidence = compute_confidence(source_type, date_published)

    result = await conn.execute(
        "UPDATE chunks SET confidence_score = $1, source_weight = $2 "
        "WHERE doc_id = $3",
        confidence,
        weight,
        doc_id,
    )
    # asyncpg возвращает строку вида "UPDATE <n>".
    updated = int(result.split()[-1]) if result else 0
    return {
        "doc_id": doc_id,
        "confidence": confidence,
        "source_weight": weight,
        "updated": updated,
    }

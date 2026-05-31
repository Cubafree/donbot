"""Чанкер текста (Этап 1).

Разбивает нормализованный текст на перекрывающиеся чанки по символам с
мягкими границами и извлекает грубую историческую разметку (период, уверенность).

NER локаций/культур отложен до Этапа 2 — location_mentions/culture_mentions
возвращаются пустыми списками. doc_id/source_weight/embedding чанкер НЕ
проставляет (это делает ingestion-агент при записи в БД).
"""

import re

# Параметры разбиения по умолчанию.
DEFAULT_TARGET_SIZE = 1200
DEFAULT_OVERLAP = 200
# Полуширина окна поиска мягкой границы вокруг целевого размера.
BOUNDARY_WINDOW = 200

# Допустимый диапазон годов для исторического периода Ростовской области.
MIN_YEAR = 1400
MAX_YEAR = 1950

# Год в формате 14xx–19xx (граница слова, чтобы не цеплять числа вроде 21900).
_YEAR_RE = re.compile(r"\b(1[4-9]\d{2})\b")
# Кандидаты мягких границ в порядке предпочтения.
_SOFT_BOUNDARIES = ("\n\n", "\n", ". ")


def _normalize(text: str) -> str:
    """Нормализация текста: схлопывание повторных пробелов/переводов строк.

    БЕЗ приведения к нижнему регистру — регистр важен для последующего NER.
    Повторяющиеся пробелы/табы схлопываются в один пробел, тройные и более
    переводы строк — в двойной (сохраняем разделение абзацев).
    """
    # Унификация переводов строк.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Горизонтальные пробелы (без \n) схлопываем в один пробел.
    text = re.sub(r"[ \t\f\v]+", " ", text)
    # Пробелы вокруг переводов строк убираем.
    text = re.sub(r" *\n *", "\n", text)
    # Три и более переводов строк → двойной (граница абзаца).
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_period(text: str) -> tuple[int | None, int | None, float]:
    """Извлечение периода (год min/max) и confidence_score из текста чанка.

    Возвращает (period_start, period_end, confidence_score):
      - диапазон годов (min != max) → confidence 0.6;
      - единственный год → confidence 0.5;
      - годов нет → (None, None, 0.4).
    """
    years = [
        int(m)
        for m in _YEAR_RE.findall(text)
        if MIN_YEAR <= int(m) <= MAX_YEAR
    ]
    if not years:
        return None, None, 0.4
    start, end = min(years), max(years)
    confidence = 0.6 if start != end else 0.5
    return start, end, confidence


def _find_soft_boundary(text: str, hard_end: int) -> int:
    """Поиск мягкой границы реза в окне [hard_end-W, hard_end+W].

    Перебираем разделители в порядке приоритета ("\n\n" → "\n" → ". ").
    Для каждого ищем ВХОЖДЕНИЕ, ближайшее к hard_end внутри окна, и режем
    сразу после него. Если ни один разделитель не найден — жёсткий срез
    по hard_end.
    """
    lo = max(0, hard_end - BOUNDARY_WINDOW)
    hi = min(len(text), hard_end + BOUNDARY_WINDOW)
    window = text[lo:hi]

    best: int | None = None
    for sep in _SOFT_BOUNDARIES:
        # Позиция конца разделителя, ближайшая к hard_end.
        candidate: int | None = None
        search_from = 0
        while True:
            idx = window.find(sep, search_from)
            if idx == -1:
                break
            cut = lo + idx + len(sep)  # абсолютная позиция конца чанка
            if candidate is None or abs(cut - hard_end) < abs(candidate - hard_end):
                candidate = cut
            search_from = idx + 1
        if candidate is not None:
            best = candidate
            break  # разделитель более высокого приоритета найден — берём его
    return best if best is not None else hard_end


def chunk_text(
    text: str,
    *,
    target_size: int = DEFAULT_TARGET_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[dict]:
    """Разбить текст на перекрывающиеся чанки с исторической разметкой.

    Параметры передаются keyword-only. Возвращает список словарей с ключами:
    text, period_start, period_end, confidence_score, location_mentions,
    culture_mentions. doc_id/source_weight/embedding НЕ заполняются.

    Разбивка по символам: целевой размер target_size, перекрытие overlap,
    мягкая граница ищется в окне [target-200, target+200].
    """
    normalized = _normalize(text)
    if not normalized:
        return []

    chunks: list[dict] = []
    n = len(normalized)
    start = 0

    while start < n:
        hard_end = start + target_size
        if hard_end >= n:
            end = n
        else:
            end = _find_soft_boundary(normalized, hard_end)
            # Защита от вырожденных случаев: граница должна продвигать курсор.
            if end <= start:
                end = min(hard_end, n)

        chunk_str = normalized[start:end].strip()
        if chunk_str:
            period_start, period_end, confidence = _extract_period(chunk_str)
            chunks.append(
                {
                    "text": chunk_str,
                    "period_start": period_start,
                    "period_end": period_end,
                    "confidence_score": confidence,
                    "location_mentions": [],  # NER отложен до Этапа 2
                    "culture_mentions": [],   # NER отложен до Этапа 2
                }
            )

        if end >= n:
            break

        # Следующий старт со сдвигом назад на overlap, но строго вперёд.
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks

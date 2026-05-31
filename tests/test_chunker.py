"""Юнит-тесты чанкера backend/ingest/chunker.py (Этап 1).

Без БД. Проверяются: разбивка на несколько чанков, наличие перекрытия,
извлечение периода (диапазон/один год/нет годов → confidence 0.6/0.5/0.4),
вырожденные входы и пустые location/culture (NER отложен до Этапа 2).
"""

from ingest.chunker import DEFAULT_OVERLAP, DEFAULT_TARGET_SIZE, chunk_text


def _make_long_text(unit: str, repeats: int) -> str:
    """Собрать длинный текст из повторяющихся предложений с мягкими границами."""
    return " ".join(f"{unit} {i}." for i in range(repeats))


# ---------------------------------------------------------------------------
# Базовая структура результата
# ---------------------------------------------------------------------------
class TestChunkStructure:
    """Форма результата: список словарей с обязательными ключами."""

    REQUIRED_KEYS = {
        "text",
        "period_start",
        "period_end",
        "confidence_score",
        "location_mentions",
        "culture_mentions",
    }

    def test_returns_list_of_dicts(self):
        # Короткий текст → один чанк-словарь.
        result = chunk_text("Небольшой текст про донскую станицу.")
        assert isinstance(result, list)
        assert len(result) >= 1
        assert isinstance(result[0], dict)

    def test_required_keys_present(self):
        # Каждый чанк содержит полный набор ключей.
        result = chunk_text("Текст про реку Дон и переправы у станицы.")
        for chunk in result:
            assert self.REQUIRED_KEYS <= set(chunk.keys())

    def test_location_and_culture_empty(self):
        # NER отложен до Этапа 2 — списки упоминаний пусты.
        result = chunk_text("Казаки основали станицу у переправы через Дон.")
        for chunk in result:
            assert chunk["location_mentions"] == []
            assert chunk["culture_mentions"] == []


# ---------------------------------------------------------------------------
# Разбивка длинного текста и перекрытие
# ---------------------------------------------------------------------------
class TestSplittingAndOverlap:
    """Длинный текст режется на >1 чанк, между соседями есть перекрытие."""

    def test_long_text_splits_into_multiple_chunks(self):
        # Текст заметно длиннее target_size → больше одного чанка.
        text = _make_long_text("Донская станица у переправы через реку", 600)
        assert len(text) > DEFAULT_TARGET_SIZE * 2
        result = chunk_text(text)
        assert len(result) > 1, "Длинный текст должен дать несколько чанков"

    def test_short_text_single_chunk(self):
        # Текст короче target_size → ровно один чанк.
        result = chunk_text("Короткая запись об основании станицы.")
        assert len(result) == 1

    def test_overlap_between_adjacent_chunks(self):
        # Хвост предыдущего чанка должен встречаться в начале следующего.
        text = _make_long_text("Уникальное предложение про донские земли", 500)
        result = chunk_text(text, target_size=400, overlap=100)
        assert len(result) >= 2

        found_overlap = False
        for prev, nxt in zip(result, result[1:]):
            # Берём хвост предыдущего чанка длиной с overlap и ищем пересечение.
            tail = prev["text"][-80:].strip()
            if tail and tail.split()[-1] in nxt["text"][:200]:
                found_overlap = True
                break
        assert found_overlap, "Между соседними чанками ожидается перекрытие"

    def test_custom_target_size_keyword_only(self):
        # Параметры keyword-only; малый target_size даёт больше чанков.
        text = _make_long_text("Фраза о казачьих поселениях", 400)
        few = chunk_text(text, target_size=2000, overlap=100)
        many = chunk_text(text, target_size=300, overlap=50)
        assert len(many) > len(few)

    def test_defaults_match_module_constants(self):
        # Дефолты совпадают с константами модуля.
        assert DEFAULT_TARGET_SIZE == 1200
        assert DEFAULT_OVERLAP == 200


# ---------------------------------------------------------------------------
# Извлечение периода и confidence
# ---------------------------------------------------------------------------
class TestPeriodExtraction:
    """Период (min/max год) и confidence: диапазон 0.6, один год 0.5, нет 0.4."""

    def test_year_range_confidence_06(self):
        # Несколько разных годов → диапазон, confidence 0.6.
        text = "Станица основана в 1749 году и существовала до 1820 года."
        result = chunk_text(text)
        assert len(result) == 1
        chunk = result[0]
        assert chunk["period_start"] == 1749
        assert chunk["period_end"] == 1820
        assert chunk["confidence_score"] == 0.6

    def test_single_year_confidence_05(self):
        # Единственный год → start == end, confidence 0.5.
        text = "Поселение упоминается в 1749 году."
        chunk = chunk_text(text)[0]
        assert chunk["period_start"] == 1749
        assert chunk["period_end"] == 1749
        assert chunk["confidence_score"] == 0.5

    def test_no_year_confidence_04(self):
        # Годов нет → период None, confidence 0.4.
        text = "Описание донского ландшафта без указания дат."
        chunk = chunk_text(text)[0]
        assert chunk["period_start"] is None
        assert chunk["period_end"] is None
        assert chunk["confidence_score"] == 0.4

    def test_out_of_range_years_ignored(self):
        # Годы вне диапазона [1400, 1950] не учитываются (например 2024).
        text = "Современная заметка от 2024 года о старой станице."
        chunk = chunk_text(text)[0]
        assert chunk["period_start"] is None
        assert chunk["period_end"] is None
        assert chunk["confidence_score"] == 0.4

    def test_multiple_years_min_max(self):
        # Из множества годов берутся min и max.
        text = "Упоминания: 1700, затем 1650, потом 1830 и снова 1750."
        chunk = chunk_text(text)[0]
        assert chunk["period_start"] == 1650
        assert chunk["period_end"] == 1830
        assert chunk["confidence_score"] == 0.6


# ---------------------------------------------------------------------------
# Вырожденные входы
# ---------------------------------------------------------------------------
class TestEdgeCases:
    """Пустые/пробельные входы дают пустой список."""

    def test_empty_string(self):
        assert chunk_text("") == []

    def test_whitespace_only(self):
        assert chunk_text("   \n\t  \n ") == []

    def test_minimal_nonempty(self):
        # Минимальный непустой текст → ровно один чанк.
        result = chunk_text("Дон.")
        assert len(result) == 1
        assert result[0]["text"]

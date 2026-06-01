"""Юнит-тесты Confidence Agent backend/agents/confidence_agent.py (§3.4).

Чистая детерминированная логика без БД: проверяется иерархия весов §3.4,
дефолт для неизвестного типа, модификатор давности по диапазонам лет и
итоговый clamp confidence в [0,1].
"""

import datetime as dt

import pytest

from agents.confidence_agent import (
    DEFAULT_WEIGHT,
    SOURCE_WEIGHTS,
    compute_confidence,
    recency_modifier,
    weight_for_source_type,
)


# ---------------------------------------------------------------------------
# Иерархия весов §3.4
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "source_type,expected",
    [
        ("field_report", 1.0),
        ("peer_reviewed", 0.9),
        ("monograph", 0.8),
        ("dissertation", 0.6),
        ("popular_book", 0.5),
        ("wiki", 0.3),
        ("forum", 0.1),
    ],
)
def test_weight_hierarchy(source_type, expected):
    assert weight_for_source_type(source_type) == expected
    assert SOURCE_WEIGHTS[source_type] == expected


def test_weight_case_insensitive():
    assert weight_for_source_type("Field_Report") == 1.0
    assert weight_for_source_type("  WIKI ") == 0.3


def test_weight_unknown_and_none_default():
    assert weight_for_source_type(None) == DEFAULT_WEIGHT
    assert weight_for_source_type("") == DEFAULT_WEIGHT
    assert weight_for_source_type("telegram_channel") == DEFAULT_WEIGHT


# ---------------------------------------------------------------------------
# Модификатор давности
# ---------------------------------------------------------------------------
def test_recency_none_neutral():
    assert recency_modifier(None) == 1.0


def test_recency_bands():
    now = dt.date(2026, 1, 1)
    assert recency_modifier(dt.date(2020, 1, 1), now=now) == 1.05   # ≤10 лет
    assert recency_modifier(dt.date(2005, 1, 1), now=now) == 1.0    # 10–30
    assert recency_modifier(dt.date(1980, 1, 1), now=now) == 0.97   # 30–60
    assert recency_modifier(dt.date(1900, 1, 1), now=now) == 0.95   # >60


def test_recency_future_date_neutral():
    now = dt.date(2026, 1, 1)
    assert recency_modifier(dt.date(2030, 1, 1), now=now) == 1.0


# ---------------------------------------------------------------------------
# Итоговый confidence
# ---------------------------------------------------------------------------
def test_compute_confidence_combines_and_clamps():
    now = dt.date(2026, 1, 1)
    # field_report (1.0) × свежесть 1.05 = 1.05 → clamp до 1.0.
    assert compute_confidence("field_report", dt.date(2024, 1, 1), now=now) == 1.0
    # wiki (0.3) × 0.95 (старое) = 0.285.
    assert compute_confidence("wiki", dt.date(1900, 1, 1), now=now) == pytest.approx(0.285)
    # unknown (0.5) без даты = 0.5.
    assert compute_confidence(None) == 0.5
    # результат всегда в [0,1].
    val = compute_confidence("monograph", dt.date(2025, 1, 1), now=now)
    assert 0.0 <= val <= 1.0

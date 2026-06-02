"""Юнит-тесты гео-фильтра релевантности populate_web (Этап 2, §3.3).

Веб-поиск (особенно EN/Tavily) дрейфует на «не те» регионы: немцы в Луизиане/
Техасе, казаки в Украине. Гео-фильтр _region_relevance отсекает страницы, не
говорящие о донском/ростовском регионе, до их попадания в архив. Тесты не ходят
в сеть и в БД — проверяют чистую функцию подсчёта упоминаний региона.
"""

import pytest

from scripts.populate_web import MIN_REGION_HITS, _region_relevance


def _kept(text: str) -> bool:
    """Прошла бы страница гео-фильтр при текущем пороге."""
    return _region_relevance(text) >= MIN_REGION_HITS


# ---------------------------------------------------------------------------
# Off-topic страницы (типичный дрейф EN-поиска) — должны отсекаться
# ---------------------------------------------------------------------------
def test_louisiana_germans_dropped():
    """Немцы в Луизиане/Новом Орлеане — не донской регион → отсев."""
    text = (
        "German Settlers in Louisiana and New Orleans. The Germans came to "
        "New Orleans and settled along the Mississippi river in Louisiana."
    )
    assert not _kept(text)


def test_texas_germans_dropped():
    """Немцы в Техас-Хилл-Кантри — не донской регион → отсев."""
    text = (
        "German Historical Sites in the Hill Country Region of Texas. "
        "Fredericksburg and New Braunfels were settled by Germans in Texas."
    )
    assert not _kept(text)


def test_unrelated_text_dropped():
    """Текст без региональных якорей → отсев."""
    assert not _kept("A history of London bridges and the abandon of old roads.")


# ---------------------------------------------------------------------------
# Релевантные страницы (донской/ростовский регион) — должны проходить
# ---------------------------------------------------------------------------
def test_don_cossacks_kept():
    """Донские казаки у Дона/Ростова/Азова → проходит."""
    text = (
        "The Don Cossacks lived along the Don river near Rostov and Azov in "
        "the Russian Empire."
    )
    assert _kept(text)


def test_nakhichevan_kept():
    """Армянская колония Нахичевань-на-Дону → проходит."""
    text = (
        "The Armenian colony of Nakhichevan-on-Don near Rostov was founded "
        "in the Russian Empire in 1779."
    )
    assert _kept(text)


def test_cyrillic_kept():
    """Кириллический текст о Ростове/Доне/Нахичевани → проходит."""
    text = "Ростов-на-Дону и Нахичевань на Дону — история донского края."
    assert _kept(text)


def test_word_boundary_no_false_positive():
    """«London/abandon» не должны давать ложный зачёт по \\bdon\\b."""
    # 'don' встречается только внутри слов → латинских хитов 0.
    text = "London abandon condition Donovan " * 5
    assert _region_relevance(text) == 0


def test_threshold_is_positive():
    """Порог релевантности — осмысленное положительное число."""
    assert MIN_REGION_HITS >= 1

"""Юнит-тесты модуля дедупликации backend/ingest/dedup.py (Этап 0).

Тесты не требуют БД: проверяются чистые функции нормализации URL,
хеширования, simhash и расстояния Хэмминга.
"""

from ingest.dedup import (
    SIMHASH_BITS,
    content_simhash,
    doc_fingerprint,
    hamming_distance,
    normalize_url,
    url_hash,
)


# ---------------------------------------------------------------------------
# normalize_url
# ---------------------------------------------------------------------------
class TestNormalizeUrl:
    """Нормализация URL: схема/хост в нижнем регистре, без хвостового слэша и фрагмента."""

    def test_scheme_and_host_lowercased(self):
        # Схема и хост приводятся к нижнему регистру.
        assert normalize_url("HTTPS://Example.COM/Path") == "https://example.com/Path"

    def test_trailing_slash_stripped(self):
        # Хвостовой слэш пути убирается.
        assert normalize_url("https://example.com/path/") == "https://example.com/path"

    def test_fragment_removed(self):
        # Фрагмент (#...) отбрасывается.
        assert (
            normalize_url("https://example.com/path#section")
            == "https://example.com/path"
        )

    def test_query_preserved(self):
        # Строка запроса сохраняется как есть.
        assert (
            normalize_url("https://example.com/p?a=1&b=2")
            == "https://example.com/p?a=1&b=2"
        )

    def test_surrounding_whitespace_trimmed(self):
        # Окружающие пробелы обрезаются.
        assert normalize_url("  https://example.com/path/  ") == "https://example.com/path"

    def test_equivalent_urls_normalize_equal(self):
        # Разные по регистру/слэшу/фрагменту, но эквивалентные URL дают один результат.
        a = normalize_url("HTTP://Example.com/Foo/#frag")
        b = normalize_url("http://example.com/Foo")
        assert a == b


# ---------------------------------------------------------------------------
# url_hash
# ---------------------------------------------------------------------------
class TestUrlHash:
    """sha256 нормализованного URL."""

    def test_is_sha256_hex(self):
        # Результат — 64-символьная hex-строка sha256.
        h = url_hash("https://example.com/page")
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    def test_deterministic(self):
        # Один и тот же URL даёт один и тот же хеш.
        assert url_hash("https://example.com/x") == url_hash("https://example.com/x")

    def test_normalization_applied_before_hash(self):
        # Эквивалентные URL (регистр/слэш/фрагмент) дают одинаковый хеш.
        assert url_hash("HTTPS://Example.com/x/#a") == url_hash("https://example.com/x")

    def test_different_urls_differ(self):
        # Разные URL дают разные хеши.
        assert url_hash("https://example.com/a") != url_hash("https://example.com/b")


# ---------------------------------------------------------------------------
# doc_fingerprint
# ---------------------------------------------------------------------------
class TestDocFingerprint:
    """Отпечаток документа: sha256 нормализованного (схлопнутые пробелы, lower) контента."""

    def test_is_sha256_hex(self):
        # Результат — 64-символьная hex-строка sha256.
        fp = doc_fingerprint("Привет мир")
        assert len(fp) == 64
        assert all(c in "0123456789abcdef" for c in fp)

    def test_deterministic(self):
        # Один и тот же контент даёт один и тот же отпечаток.
        assert doc_fingerprint("текст документа") == doc_fingerprint("текст документа")

    def test_whitespace_collapsed(self):
        # Разные пробельные последовательности схлопываются — отпечаток совпадает.
        assert doc_fingerprint("a   b\n\tc") == doc_fingerprint("a b c")

    def test_case_insensitive(self):
        # Регистр не влияет на отпечаток.
        assert doc_fingerprint("Текст") == doc_fingerprint("текст")

    def test_leading_trailing_whitespace_ignored(self):
        # Окружающие пробелы не влияют.
        assert doc_fingerprint("   слово   ") == doc_fingerprint("слово")

    def test_different_content_differs(self):
        # Разный контент даёт разные отпечатки.
        assert doc_fingerprint("один") != doc_fingerprint("другой")


# ---------------------------------------------------------------------------
# content_simhash
# ---------------------------------------------------------------------------
class TestContentSimhash:
    """SimHash контента: 64-битный hex фиксированной ширины."""

    def test_fixed_width_16_hex_chars(self):
        # 64 бита = 16 hex-символов, ширина фиксирована (с ведущими нулями).
        assert len(content_simhash("слово")) == 16
        assert len(content_simhash("a")) == 16
        # Даже пустой/нулевой simhash должен иметь фиксированную ширину.
        assert len(content_simhash("")) == 16

    def test_only_hex_chars(self):
        # Только hex-символы.
        sh = content_simhash("какой-то текст про Дон и Ростов")
        assert all(c in "0123456789abcdef" for c in sh)

    def test_deterministic(self):
        # Один и тот же текст даёт один и тот же simhash.
        assert content_simhash("Ростовская область") == content_simhash("Ростовская область")

    def test_bits_constant_is_64(self):
        # Контракт ширины: SIMHASH_BITS == 64.
        assert SIMHASH_BITS == 64

    def test_similar_texts_close(self):
        # Похожие тексты имеют малое расстояние Хэмминга, отличные — большее.
        base = "история донского края в семнадцатом веке про казаков"
        similar = "история донского края в семнадцатом веке про казаков и реки"
        different = "квантовая физика и теория относительности эйнштейна"
        d_similar = hamming_distance(content_simhash(base), content_simhash(similar))
        d_different = hamming_distance(content_simhash(base), content_simhash(different))
        assert d_similar < d_different


# ---------------------------------------------------------------------------
# hamming_distance
# ---------------------------------------------------------------------------
class TestHammingDistance:
    """Расстояние Хэмминга между двумя simhash-строками (hex)."""

    def test_identical_is_zero(self):
        # Одинаковые отпечатки — расстояние 0.
        assert hamming_distance("00ff", "00ff") == 0

    def test_single_bit_difference(self):
        # 0x0 vs 0x1 отличаются на один бит.
        assert hamming_distance("0", "1") == 1

    def test_known_value(self):
        # 0xF (1111) vs 0x0 (0000) — четыре отличающихся бита.
        assert hamming_distance("f", "0") == 4

    def test_symmetric(self):
        # Расстояние симметрично.
        assert hamming_distance("a3", "5c") == hamming_distance("5c", "a3")

    def test_full_width_simhash(self):
        # Расстояние корректно для 16-символьных hex (64 бита).
        a = content_simhash("текст один")
        b = content_simhash("текст один")
        assert hamming_distance(a, b) == 0

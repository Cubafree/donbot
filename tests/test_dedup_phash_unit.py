"""Юнит-тесты phash-дедупа карт backend/ingest/dedup.py (Этап 3, §9.2).

perceptual_hash: онлайн через imagehash+Pillow, офлайн-fallback —
sha256(image)[:16] (детерминированный ключ для идентичных байтов). Тесты не
требуют установленных Pillow/imagehash и моделируют их отсутствие через
monkeypatch ImportError. Кейсы 8–10 из §9.2.
"""

import builtins

import pytest

from ingest.dedup import hamming_distance, perceptual_hash


# ---------------------------------------------------------------------------
# Кейс 8 — детерминированность и формат хеша
# ---------------------------------------------------------------------------
def test_perceptual_hash_deterministic():
    """Один и тот же image → один hash; ширина 16 hex, валидный hex."""
    image = b"\x89PNG\r\n\x1a\n" + b"map-bytes" * 8
    h1 = perceptual_hash(image)
    h2 = perceptual_hash(image)

    assert h1 == h2
    assert isinstance(h1, str)
    assert len(h1) == 16
    # Валидный hex (не бросает).
    int(h1, 16)


# ---------------------------------------------------------------------------
# Кейс 9 — офлайн-fallback без Pillow/imagehash через ImportError
# ---------------------------------------------------------------------------
def test_perceptual_hash_offline_fallback(monkeypatch):
    """Без Pillow/imagehash (ImportError) → sha-fallback стабилен, hamming применим."""
    real_import = builtins.__import__

    def _no_imaging(name, *args, **kwargs):
        # Эмулируем отсутствие опциональных пакетов изображений.
        if name in ("imagehash", "PIL") or name.startswith("PIL."):
            raise ImportError(f"моделируемое отсутствие пакета {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_imaging)

    image = b"identical-map-bytes"
    h1 = perceptual_hash(image)
    h2 = perceptual_hash(image)

    # Fallback не пробрасывает ImportError наружу и стабилен.
    assert h1 == h2
    assert len(h1) == 16
    int(h1, 16)

    # Разные байты → (как правило) разный хеш; идентичные → расстояние 0.
    assert hamming_distance(h1, h2) == 0
    other = perceptual_hash(b"completely-different-map")
    # hamming применим к двум sha-fallback значениям.
    assert hamming_distance(h1, other) >= 0


# ---------------------------------------------------------------------------
# Кейс 10 — hamming_distance на phash
# ---------------------------------------------------------------------------
def test_hamming_on_phash():
    """Два phash → hamming_distance корректен; 0 для идентичных."""
    a = perceptual_hash(b"map-A-bytes")
    b = perceptual_hash(b"map-A-bytes")
    c = perceptual_hash(b"map-C-bytes")

    # Идентичный вход → идентичный хеш → расстояние 0.
    assert hamming_distance(a, b) == 0
    # Симметричность и неотрицательность.
    assert hamming_distance(a, c) == hamming_distance(c, a)
    assert hamming_distance(a, c) >= 0

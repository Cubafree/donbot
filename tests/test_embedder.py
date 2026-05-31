"""Юнит-тесты эмбеддеров backend/ingest/embedder.py (Этап 1).

Без БД и без сети. Проверяется офлайн-fallback HashEmbedder: фабрика без
ключа, размерность 1536, детерминизм, лексическая близость (smoke) и
согласованность embed_batch с embed_text.

ВАЖНО: HashEmbedder — lexical fallback, а не настоящая семантика; тесты
близости опираются на общие токены, а не на синонимы.
"""

import math
import os

import pytest

from ingest.embedder import (
    EMBEDDING_DIM,
    HashEmbedder,
    get_embedder,
)


def _cosine(a: list[float], b: list[float]) -> float:
    """Косинусная близость двух векторов (предполагаются L2-нормированными)."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@pytest.fixture
def no_openai_key(monkeypatch):
    """Гарантировать отсутствие OPENAI_API_KEY в окружении на время теста."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return None


# ---------------------------------------------------------------------------
# Фабрика get_embedder
# ---------------------------------------------------------------------------
class TestGetEmbedder:
    """Выбор провайдера по наличию ключа."""

    def test_no_key_returns_hash_embedder(self, no_openai_key):
        # Без ключа фабрика отдаёт офлайн-fallback HashEmbedder.
        embedder = get_embedder()
        assert isinstance(embedder, HashEmbedder)

    def test_embedding_dim_constant(self):
        # Контракт размерности совпадает со схемой chunks.embedding vector(1536).
        assert EMBEDDING_DIM == 1536


# ---------------------------------------------------------------------------
# HashEmbedder.embed_text
# ---------------------------------------------------------------------------
class TestEmbedText:
    """Одиночный эмбеддинг: размерность, тип, детерминизм."""

    def test_length_is_1536(self):
        # Вектор имеет ровно EMBEDDING_DIM значений.
        vector = HashEmbedder().embed_text("донские казачьи станицы у переправ")
        assert len(vector) == EMBEDDING_DIM == 1536

    def test_values_are_floats(self):
        # Все компоненты — числа с плавающей точкой.
        vector = HashEmbedder().embed_text("текст про реку Дон")
        assert all(isinstance(x, float) for x in vector)

    def test_deterministic(self):
        # Один и тот же текст → идентичный вектор.
        emb = HashEmbedder()
        text = "немецкие колонии и качество почвы на юге"
        assert emb.embed_text(text) == emb.embed_text(text)

    def test_l2_normalized(self):
        # Ненулевой вектор L2-нормирован (норма ≈ 1).
        vector = HashEmbedder().embed_text("станица на Дону")
        norm = math.sqrt(sum(x * x for x in vector))
        assert norm == pytest.approx(1.0, abs=1e-6)

    def test_empty_text_zero_vector(self):
        # Пустой текст → нулевой вектор фиксированной длины (нормализация не делит на ноль).
        vector = HashEmbedder().embed_text("")
        assert len(vector) == EMBEDDING_DIM
        assert all(x == 0.0 for x in vector)


# ---------------------------------------------------------------------------
# Лексическая близость (smoke)
# ---------------------------------------------------------------------------
class TestLexicalSimilarity:
    """Похожие по лексике тексты косинусно ближе, чем непохожие."""

    def test_similar_closer_than_dissimilar(self):
        emb = HashEmbedder()
        base = "донские казачьи станицы у речных переправ на Дону"
        similar = "казачьи станицы и переправы на реке Дон у донских земель"
        different = "немецкие колонии и качество чернозёмной почвы в степи"

        v_base = emb.embed_text(base)
        v_similar = emb.embed_text(similar)
        v_different = emb.embed_text(different)

        sim_similar = _cosine(v_base, v_similar)
        sim_different = _cosine(v_base, v_different)
        assert sim_similar > sim_different, (
            "Лексически похожий текст должен быть ближе непохожего"
        )

    def test_identical_similarity_is_one(self):
        # Идентичный текст → косинус ≈ 1.
        emb = HashEmbedder()
        text = "качество почвы в немецких колониях"
        assert _cosine(emb.embed_text(text), emb.embed_text(text)) == pytest.approx(
            1.0, abs=1e-6
        )


# ---------------------------------------------------------------------------
# embed_batch
# ---------------------------------------------------------------------------
class TestEmbedBatch:
    """Батч согласован с одиночным вызовом."""

    def test_batch_matches_single(self):
        # Каждый вектор батча совпадает с одиночным embed_text.
        emb = HashEmbedder()
        texts = [
            "донские казачьи станицы",
            "немецкие колонии",
            "реки и переправы",
        ]
        batch = emb.embed_batch(texts)
        assert len(batch) == len(texts)
        for text, vector in zip(texts, batch):
            assert vector == emb.embed_text(text)

    def test_batch_each_len_1536(self):
        # Каждый вектор батча имеет правильную размерность.
        batch = HashEmbedder().embed_batch(["a", "b"])
        assert all(len(v) == EMBEDDING_DIM for v in batch)

    def test_empty_batch(self):
        # Пустой батч → пустой список.
        assert HashEmbedder().embed_batch([]) == []

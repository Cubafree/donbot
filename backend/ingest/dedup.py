"""Дедупликация документов (Этап 0).

Содержит вычисление url_hash (sha256 нормализованного URL) и
doc_fingerprint (simhash контента), а также проверку дублей по обоим
признакам в таблицах documents/seen_documents.

content_simhash хранится как TEXT; близость дублей определяется
расстоянием Хэмминга в коде.
"""

import hashlib
import re
from urllib.parse import urlsplit, urlunsplit

import asyncpg

# Длина simhash в битах.
SIMHASH_BITS = 64
# Порог расстояния Хэмминга, при котором документы считаются почти-дублями.
SIMHASH_THRESHOLD = 3


def normalize_url(url: str) -> str:
    """Нормализация URL: нижний регистр схемы/хоста, без хвостового слэша и фрагмента."""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/")
    # Отбрасываем фрагмент, сохраняем query как есть.
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def url_hash(url: str) -> str:
    """sha256 нормализованного URL (hex-строка)."""
    return hashlib.sha256(normalize_url(url).encode("utf-8")).hexdigest()


def _tokenize(text: str) -> list[str]:
    """Разбиение текста на токены (слова) в нижнем регистре."""
    return re.findall(r"\w+", text.lower())


def content_simhash(text: str) -> str:
    """SimHash контента (64-битный) как hex-строка фиксированной ширины."""
    vector = [0] * SIMHASH_BITS
    for token in _tokenize(text):
        # Хеш токена, обрезанный до SIMHASH_BITS.
        h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) & (
            (1 << SIMHASH_BITS) - 1
        )
        for i in range(SIMHASH_BITS):
            vector[i] += 1 if (h >> i) & 1 else -1
    fingerprint = 0
    for i in range(SIMHASH_BITS):
        if vector[i] > 0:
            fingerprint |= 1 << i
    # Фиксированная ширина hex для 64 бит.
    return f"{fingerprint:016x}"


def doc_fingerprint(text: str) -> str:
    """Отпечаток документа: sha256 нормализованного (collapsed whitespace) контента."""
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def hamming_distance(hex_a: str, hex_b: str) -> int:
    """Расстояние Хэмминга между двумя simhash-строками (hex)."""
    return bin(int(hex_a, 16) ^ int(hex_b, 16)).count("1")


async def is_duplicate(
    conn: asyncpg.Connection,
    url: str,
    text: str,
) -> bool:
    """Проверка, является ли документ дублем.

    Дубль если совпал url_hash ИЛИ doc_fingerprint в documents
    или seen_documents. Близкие simhash также трактуются как дубль.
    """
    u_hash = url_hash(url)
    fp = doc_fingerprint(text)
    sim = content_simhash(text)

    # Точное совпадение по url_hash или doc_fingerprint в обеих таблицах.
    exact = await conn.fetchval(
        """
        SELECT 1
        FROM documents
        WHERE url_hash = $1 OR doc_fingerprint = $2
        UNION ALL
        SELECT 1
        FROM seen_documents
        WHERE url_hash = $1 OR doc_fingerprint = $2
        LIMIT 1
        """,
        u_hash,
        fp,
    )
    if exact:
        return True

    # Почти-дубль по simhash: сравниваем с ранее увиденными отпечатками.
    rows = await conn.fetch(
        "SELECT content_simhash FROM seen_documents WHERE content_simhash IS NOT NULL"
    )
    for row in rows:
        if hamming_distance(sim, row["content_simhash"]) <= SIMHASH_THRESHOLD:
            return True

    return False

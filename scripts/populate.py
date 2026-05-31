"""Идемпотентное наполнение базы (Этап 2).

CLI-скрипт `python scripts/populate.py`: bulk-ingest seed-источников (PDF/URL)
+ full-refresh справочника known_settlements из ОКН-фикстуры. Безопасен к
повторному запуску: PDF дедуплицируются (url_hash/fingerprint Этапа 1), ОКН
перезагружаются в идентичный набор (load_settlements делает DELETE+INSERT).

Web-режим (URL) деградирует мягко: если crawl4ai не установлен, ingest_url
поднимает RuntimeError — мы логируем и пропускаем, не падая. Seed-списки могут
быть пустыми — тогда скрипт грузит только ОКН (валидный «зелёный» прогон).

Запуск вне compose использует host=localhost по умолчанию; внутри compose —
переопределяется env POSTGRES_HOST=postgres.
"""

import asyncio
import json
import logging
import os

import asyncpg

from agents.ingestion_agent import ingest_pdf, ingest_url
from ingest.okn_loader import load_settlements, parse_okn

logger = logging.getLogger("populate")

# Seed-список. PDF — по локальным путям; web — по URL (graceful skip без crawl4ai).
SEED_PDFS: list[str] = [
    # TODO: заполнить реальными путями PDF, напр. "data/seed/<file>.pdf"
]
SEED_URLS: list[str] = [
    # TODO: заполнить реальными URL; web-режим: RuntimeError → skip с логом
]
# Дефолт — существующая фикстура; реальный источник подключается сменой env.
OKN_FIXTURE = os.getenv("OKN_FIXTURE", "tests/fixtures/okn_sample.json")


def _pool_kwargs() -> dict:
    """Параметры пула asyncpg из окружения (host по умолчанию localhost)."""
    return dict(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "donskoy"),
        user=os.getenv("POSTGRES_USER", "donskoy"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
        min_size=1,
        max_size=5,
    )


def _load_okn_json(path: str) -> list:
    """Прочитать JSON-фикстуру ОКН (UTF-8). Путь относителен корню репозитория."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _bump_pdf(stats: dict, status: str) -> None:
    """Учесть статус PDF-ingest в счётчиках (ingested|duplicate|empty)."""
    if status == "ingested":
        stats["pdf_ingested"] += 1
    elif status == "duplicate":
        stats["pdf_duplicate"] += 1
    else:
        # empty или иной неуспешный статус.
        stats["pdf_failed"] += 1


async def populate() -> dict:
    """Идемпотентно наполнить базу seed-источниками и ОКН-фикстурой."""
    pool = await asyncpg.create_pool(**_pool_kwargs())
    stats = {
        "pdf_ingested": 0,
        "pdf_duplicate": 0,
        "pdf_failed": 0,
        "url_ingested": 0,
        "url_skipped": 0,
        "settlements": 0,
    }
    try:
        async with pool.acquire() as conn:
            # 1) PDF: читаем байты, ingest_pdf (dedup внутри → повтор безопасен).
            for path in SEED_PDFS:
                try:
                    with open(path, "rb") as f:
                        content = f.read()
                    res = await ingest_pdf(conn, content, source_type="pdf-seed")
                    _bump_pdf(stats, res["status"])
                except FileNotFoundError:
                    logger.warning("PDF not found, skip: %s", path)
                    stats["pdf_failed"] += 1
                except Exception as exc:  # noqa: BLE001 — изолируем сбой источника
                    logger.error("PDF ingest failed %s: %s", path, exc)
                    stats["pdf_failed"] += 1

            # 2) URL: web-режим может быть недоступен (crawl4ai не установлен).
            for url in SEED_URLS:
                try:
                    res = await ingest_url(conn, url, source_type="web-seed")
                    if res["status"] == "ingested":
                        stats["url_ingested"] += 1
                    else:
                        # duplicate/empty — повтор безопасен.
                        stats["url_skipped"] += 1
                except RuntimeError as exc:
                    # crawl4ai not installed → graceful skip, НЕ падаем.
                    logger.warning("web ingest unavailable, skip %s: %s", url, exc)
                    stats["url_skipped"] += 1

            # 3) known_settlements: full-refresh из фикстуры (идемпотентно).
            raw = _load_okn_json(OKN_FIXTURE)
            records = parse_okn(raw)  # фильтрует записи без координат
            stats["settlements"] = await load_settlements(conn, records)
    finally:
        await pool.close()

    logger.info("populate done: %s", stats)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(populate())

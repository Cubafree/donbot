"""Веб-наполнение базы (Этап 2, §3.3): discover → fetch → ingest.

Прогоняет search_agent.discover_sources по культурным темам, скачивает найденные
страницы лёгким HTTP-клиентом (httpx + stdlib HTML→text, БЕЗ Crawl4AI/playwright)
и грузит их через ingestion_agent._ingest_text. Эмбеддинги — HashEmbedder
(офлайн, без OPENAI_API_KEY) → наполнение бесплатно, LLM-бюджет не тратится.

Идемпотентно: повторные URL/контент дедуплицируются (is_duplicate Этапа 1).
source_type/вес назначаются эвристикой по домену (§3.4). Сетевые сбои отдельных
URL изолируются (логируются и пропускаются), скрипт не падает.

Запуск (вне compose):
  set -a && . ./.env && set +a
  POSTGRES_HOST=localhost PYTHONPATH=backend python scripts/populate_web.py
"""

import asyncio
import logging
import os
import re
from html.parser import HTMLParser
from urllib.parse import urlparse

import asyncpg
import httpx

from agents.confidence_agent import weight_for_source_type
from agents.ingestion_agent import _ingest_text, extract_pdf_text
from agents.search_agent import THEME_QUERIES, discover_sources

logger = logging.getLogger("populate_web")

# Сколько URL-кандидатов запрашивать на тему.
PER_THEME = int(os.getenv("POPULATE_PER_THEME", "10"))
# Минимальная длина извлечённого текста, чтобы считать страницу содержательной.
MIN_TEXT_LEN = 400
_HTTP_TIMEOUT = 20.0
_UA = "Mozilla/5.0 (compatible; DonskoyArchivist/0.2; +https://github.com/Cubafree/donbot)"

# Гео-фильтр релевантности: веб-поиск (особенно EN/Tavily) дрейфует на однокультурные,
# но «не те» регионы (немцы в Луизиане/Техасе, казаки в Украине). Чтобы не засорять
# архив, страница должна реально говорить о донском/ростовском регионе — иначе пропуск.
# Латиница — по границам слова (чтобы "don" не ловил "London/abandon"), кириллица —
# подстрокой. Порог по числу упоминаний отсекает случайные единичные совпадения.
_REGION_ANCHORS_LATIN = (
    r"\bdon\b", r"\bdon river\b", r"\brostov\b", r"\bnakhichevan\b",
    r"\bnakhijevan\b", r"\bnor[\s-]?nakhichevan\b", r"\bazov\b",
    r"\btaganrog\b", r"\brussia\b", r"\brussian empire\b",
)
_REGION_ANCHORS_CYR = (
    "дон", "ростов", "нахичеван", "нор-нахичеван", "азов",
    "таганрог", "росси",  # росси(я/йской)
)
# Сколько суммарных упоминаний региона требуется для зачёта релевантности.
MIN_REGION_HITS = int(os.getenv("POPULATE_MIN_REGION_HITS", "3"))
_RE_LATIN = re.compile("|".join(_REGION_ANCHORS_LATIN), re.IGNORECASE)


def _region_relevance(text: str) -> int:
    """Число упоминаний донского/ростовского региона в тексте (лат.+кир.)."""
    low = text.lower()
    hits = len(_RE_LATIN.findall(low))
    for anchor in _REGION_ANCHORS_CYR:
        hits += low.count(anchor)
    return hits


class _TextExtractor(HTMLParser):
    """Минимальный HTML→text: выкидывает script/style, собирает видимый текст."""

    _SKIP_TAGS = {"script", "style", "noscript", "template"}

    def __init__(self):
        super().__init__()
        self._skip = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP_TAGS:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP_TAGS and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            t = data.strip()
            if t:
                self.parts.append(t)


def _html_to_text(html: str) -> str:
    p = _TextExtractor()
    p.feed(html)
    return " ".join(p.parts)


def _classify(url: str) -> str:
    """Грубая классификация типа источника по домену (для веса §3.4)."""
    host = urlparse(url).netloc.lower()
    academic = ("cyberleninka", "elibrary", "jstor", "academia.edu",
                "springer", "doi.org", "d-nb.info", "researchgate")
    if any(a in host for a in academic):
        return "peer_reviewed"
    if any(w in host for w in ("wikipedia", "encyclopedia", "britannica")):
        return "wiki"
    if any(b in host for b in ("blogspot", "livejournal", "forum", "reddit", "vk.com")):
        return "forum"
    return "popular_book"


def _fetch_text(client: httpx.Client, url: str) -> str:
    """Скачать URL и извлечь текст. PDF → PyMuPDF, иначе HTML→text."""
    resp = client.get(url, timeout=_HTTP_TIMEOUT, follow_redirects=True,
                      headers={"User-Agent": _UA})
    resp.raise_for_status()
    ctype = resp.headers.get("content-type", "").lower()
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        return extract_pdf_text(resp.content)
    return _html_to_text(resp.text)


def _pool_kwargs() -> dict:
    return dict(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "donskoy"),
        user=os.getenv("POSTGRES_USER", "donskoy"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
        min_size=1,
        max_size=5,
    )


async def populate_web(themes: list[str] | None = None) -> dict:
    """Наполнить базу веб-источниками по темам. Возвращает сводную статистику."""
    selected = themes or list(THEME_QUERIES)
    stats = {
        "discovered": 0, "ingested": 0, "duplicate": 0,
        "empty": 0, "off_topic": 0, "failed": 0, "chunks": 0, "by_theme": {},
    }
    pool = await asyncpg.create_pool(**_pool_kwargs())
    client = httpx.Client()
    try:
        for theme in selected:
            candidates = await discover_sources(theme, max_results=PER_THEME)
            stats["discovered"] += len(candidates)
            t_ing = 0
            logger.info("theme %s: %d кандидатов", theme, len(candidates))
            for c in candidates:
                url = c["url"]
                try:
                    text = await asyncio.to_thread(_fetch_text, client, url)
                except Exception as exc:  # noqa: BLE001 — изолируем сбой URL
                    logger.warning("fetch failed %s: %s", url, exc)
                    stats["failed"] += 1
                    continue
                if len(text) < MIN_TEXT_LEN:
                    stats["empty"] += 1
                    continue
                hits = _region_relevance(text)
                if hits < MIN_REGION_HITS:
                    logger.info("off-topic (region hits=%d) %s", hits, url)
                    stats["off_topic"] += 1
                    continue
                stype = _classify(url)
                weight = weight_for_source_type(stype)
                try:
                    async with pool.acquire() as conn:
                        res = await _ingest_text(
                            conn, url=url, text=text,
                            source_type=stype, source_weight=weight,
                        )
                except Exception as exc:  # noqa: BLE001 — изолируем сбой записи
                    logger.warning("ingest failed %s: %s", url, exc)
                    stats["failed"] += 1
                    continue
                status = res["status"]
                if status == "ingested":
                    stats["ingested"] += 1
                    stats["chunks"] += res["chunk_count"]
                    t_ing += 1
                elif status == "duplicate":
                    stats["duplicate"] += 1
                else:
                    stats["empty"] += 1
            stats["by_theme"][theme] = t_ing
    finally:
        client.close()
        await pool.close()

    logger.info("populate_web done: %s", stats)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    asyncio.run(populate_web())

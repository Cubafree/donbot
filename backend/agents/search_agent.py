"""Search Agent (Этап 2, спек §3.3) — веб-обнаружение источников.

discover_sources(theme) формулирует поисковые запросы RU + EN по культурной теме
и возвращает кандидатов-URL с оценкой релевантности для последующего ingestion:
  - EN-запросы → Tavily API (REST, ключ TAVILY_API_KEY);
  - RU-запросы → Яндекс XML API (ключи YANDEX_XML_USER + YANDEX_XML_KEY);
  - оба провайдера ОПЦИОНАЛЬНЫ: при отсутствии ключей/сбое → пустой список и
    предупреждение в лог (никогда не падаем). Полностью офлайн-режим даёт [].

Этот агент НЕ скачивает контент — только находит URL. Скачивание/чанкинг —
задача ingestion_agent (§3.3). Сетевые вызовы блокирующие (urllib), поэтому
обёрнуты в asyncio.to_thread (как qa_agent). Дедуп по URL, сортировка по score.
"""

import asyncio
import json
import logging
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)

# Эндпоинты провайдеров.
_TAVILY_URL = "https://api.tavily.com/search"
_YANDEX_URL = "https://yandex.ru/search/xml"

# Таймаут сетевых вызовов (секунды).
_HTTP_TIMEOUT = float(os.getenv("SEARCH_HTTP_TIMEOUT", "15"))

# Поисковые запросы по темам (RU → Яндекс, EN → Tavily). Темы соответствуют
# культурным профилям §5.1 и критерию готовности Этапа 2 (§8: казаки, немецкие
# колонии, армяне, калмыки, ногайцы).
THEME_QUERIES: dict[str, dict[str, list[str]]] = {
    "cossacks": {
        "ru": [
            "история донских казачьих станиц расселение XVI-XVIII век",
            "донские казаки поселения у переправ Дон археология",
        ],
        "en": [
            "Don Cossacks settlements history 16th-18th century Rostov region",
            "Don Cossack Host stanitsa villages lower Don river history",
            "Cossacks Rostov-on-Don Azov fortress history Russian Empire",
        ],
    },
    "german_colonies": {
        "ru": [
            "немецкие колонии Ростовская область XIX век история расселение",
            "поволжские немцы колонисты Дон поселения качество почвы",
        ],
        "en": [
            "German colonists Don region Russia 19th century settlements history",
            "Germans from Russia Black Sea Volga colonists Don steppe history",
            "Mennonite German colonies southern Russia Don region history",
        ],
    },
    "armenians": {
        "ru": [
            "армяне Нахичевань-на-Дону история основание расселение XVIII век",
            "армянские поселения Дон торговые пути Нор-Нахичеван",
        ],
        "en": [
            "Armenian settlements Nakhichevan-on-Don history 18th century",
            "Nor Nakhichevan Armenian colony Don Rostov founding history",
            "Armenians Crimea resettlement Nakhichevan-on-Don 1779 history",
        ],
    },
    "kalmyks": {
        "ru": [
            "калмыки Дон кочевые маршруты сезонные стоянки XVII-XVIII век",
            "калмыцкие улусы расселение Ростовская область история",
        ],
        "en": [
            "Kalmyk nomadic routes Don region Russia 17th-18th century history",
            "Kalmyk Khanate Don steppe migration Russian Empire history",
        ],
    },
    "nogais": {
        "ru": [
            "ногайцы Дон кочевые стоянки переправы XVI век Золотая Орда",
            "ногайская орда расселение нижний Дон история",
        ],
        "en": [
            "Nogai Horde lower Don region Russia 16th century history",
            "Nogai nomads Azov Don steppe Golden Horde settlements history",
        ],
    },
}


def _tavily_search(query: str, *, max_results: int) -> list[dict]:
    """EN-поиск через Tavily REST. [] при отсутствии ключа/сбое (graceful)."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return []

    payload = json.dumps(
        {
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        _TAVILY_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 — сеть опциональна, не валим агент
        logger.warning("Tavily search failed for %r: %s", query, exc)
        return []

    results = []
    for item in data.get("results", []):
        url = item.get("url")
        if not url:
            continue
        results.append(
            {
                "url": url,
                "title": item.get("title", ""),
                # Tavily отдаёт score в [0,1]; нормализуем отсутствие в 0.5.
                "score": float(item.get("score", 0.5)),
                "source": "tavily",
                "query": query,
            }
        )
    return results


def _yandex_search(query: str, *, max_results: int) -> list[dict]:
    """RU-поиск через Яндекс XML. [] при отсутствии ключей/сбое (graceful)."""
    user = os.getenv("YANDEX_XML_USER")
    key = os.getenv("YANDEX_XML_KEY")
    if not user or not key:
        return []

    params = urllib.parse.urlencode(
        {
            "user": user,
            "key": key,
            "query": query,
            "l10n": "ru",
            "groupby": f"attr=d.mode=flat.groups-on-page={max_results}.docs-in-group=1",
        }
    )
    url = f"{_YANDEX_URL}?{params}"
    try:
        with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT) as resp:
            raw = resp.read().decode("utf-8")
        root = ET.fromstring(raw)
    except Exception as exc:  # noqa: BLE001 — сеть опциональна, не валим агент
        logger.warning("Yandex search failed for %r: %s", query, exc)
        return []

    # Яндекс может вернуть <error> вместо результатов (лимит/невалидный ключ).
    error = root.find(".//error")
    if error is not None:
        logger.warning("Yandex XML error for %r: %s", query, error.text)
        return []

    results = []
    docs = root.findall(".//doc")
    total = max(len(docs), 1)
    for rank, doc in enumerate(docs):
        url_el = doc.find("url")
        if url_el is None or not url_el.text:
            continue
        title_el = doc.find("title")
        title = "".join(title_el.itertext()) if title_el is not None else ""
        # Яндекс XML не отдаёт числовой score — приближаем по рангу: топ→0.9.
        score = round(0.9 * (1.0 - rank / total), 4)
        results.append(
            {
                "url": url_el.text,
                "title": title,
                "score": score,
                "source": "yandex",
                "query": query,
            }
        )
    return results


def _discover_sync(theme: str, *, max_results: int) -> list[dict]:
    """Синхронное обнаружение: RU(Яндекс) + EN(Tavily), дедуп, сортировка."""
    queries = THEME_QUERIES.get(theme)
    if queries is None:
        raise ValueError(
            f"unknown theme {theme!r}; known: {sorted(THEME_QUERIES)}"
        )

    raw: list[dict] = []
    for q in queries.get("ru", []):
        raw.extend(_yandex_search(q, max_results=max_results))
    for q in queries.get("en", []):
        raw.extend(_tavily_search(q, max_results=max_results))

    if not raw:
        logger.warning(
            "discover_sources(%r): провайдеры недоступны (нет ключей "
            "TAVILY_API_KEY/YANDEX_XML_*) — пустой результат", theme
        )
        return []

    # Дедуп по URL, оставляя кандидата с максимальным score.
    best: dict[str, dict] = {}
    for item in raw:
        cur = best.get(item["url"])
        if cur is None or item["score"] > cur["score"]:
            best[item["url"]] = {**item, "theme": theme}

    ranked = sorted(best.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:max_results]


async def discover_sources(theme: str, *, max_results: int = 10) -> list[dict]:
    """Найти URL-кандидаты по культурной теме (§3.3).

    Возвращает список dict с ключами url, title, score, source, query, theme,
    отсортированный по score desc и обрезанный до max_results. Неизвестная тема
    → ValueError. Отсутствие ключей провайдеров → пустой список (graceful).
    Блокирующие сетевые вызовы выполняются в asyncio.to_thread.
    """
    if not theme or not theme.strip():
        raise ValueError("theme must not be empty")
    return await asyncio.to_thread(
        _discover_sync, theme.strip(), max_results=max_results
    )


async def discover_all(
    themes: list[str] | None = None, *, max_results: int = 10
) -> dict[str, list[dict]]:
    """Обнаружение по всем (или заданным) темам → {theme: [кандидаты]}."""
    selected = themes if themes is not None else list(THEME_QUERIES)
    out: dict[str, list[dict]] = {}
    for theme in selected:
        out[theme] = await discover_sources(theme, max_results=max_results)
    return out

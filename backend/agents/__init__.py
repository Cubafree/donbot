"""Пакет агентов «Донской Архивариус» (Этап 1).

Экспортирует публичные точки входа ingestion-агента.
"""

from agents.ingestion_agent import ingest_pdf, ingest_url

__all__ = ["ingest_url", "ingest_pdf"]

"""News and research source tools."""

from __future__ import annotations

import logging

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools.arxiv import ArxivQueryRun

logger = logging.getLogger(__name__)


def search_web(query: str) -> str:
    """Search public web results."""
    try:
        search = DuckDuckGoSearchRun()
        return str(search.run(query))
    except Exception as exc:  # noqa: BLE001
        logger.warning("search_web_failed", extra={"error": str(exc)})
        return ""


def search_academic(query: str) -> str:
    """Search academic papers by query."""
    try:
        search = ArxivQueryRun()
        return str(search.run(query))
    except Exception as exc:  # noqa: BLE001
        logger.warning("search_academic_failed", extra={"error": str(exc)})
        return ""


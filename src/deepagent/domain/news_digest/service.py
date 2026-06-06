"""News digest service for the end-to-end sample task."""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime

from deepagent.domain.news_digest.models import NewsDigest, NewsItem
from deepagent.domain.news_digest.renderer import render_news_digest_markdown
from deepagent.memory.knowledge_base import KnowledgeBase, KnowledgeDocument
from deepagent.tools.manager import ToolManager

logger = logging.getLogger(__name__)


class NewsDigestService:
    """Build AI news markdown report from tool outputs."""

    def __init__(self, tools: ToolManager, knowledge_base: KnowledgeBase | None = None) -> None:
        self._tools = tools
        self._kb = knowledge_base or KnowledgeBase()

    async def build_markdown_report(self, query: str) -> tuple[NewsDigest, str]:
        """Fetch latest news and render markdown output."""
        web_raw = await self._tools.execute_tool("search_web", query=query)
        academic_raw = await self._tools.execute_tool("search_academic", query=query)
        items = _deduplicate_items(
            [
                _build_item("Web", query, web_raw, "应用"),
                _build_item("Arxiv", query, academic_raw, "模型"),
            ]
        )
        self._kb.add_documents(
            [
                KnowledgeDocument(
                    doc_id=f"digest_{idx}",
                    text=f"{item.title}\n{item.summary}",
                    source=str(item.source_url),
                )
                for idx, item in enumerate(items)
            ]
        )
        digest = NewsDigest(
            report_title="最新 AI 科技资讯简报",
            highlights=[f"{item.title}: {item.summary[:64]}" for item in items],
            sections=_group_by_category(items),
            uncertainty=[
                "外部检索源可能存在延迟或摘要误差。",
                "若关键信息仅单一来源出现，需要二次核验。",
            ],
        )
        return digest, render_news_digest_markdown(digest)


def _build_item(source_name: str, query: str, raw_text: str, category: str) -> NewsItem:
    now = datetime.now(UTC).isoformat()
    content = raw_text.strip() or f"未检索到有效结果，建议重试关键词: {query}"
    title = f"{source_name} · {query[:36]}"
    summary = content[:280]
    source_url = f"https://example.com/{source_name.lower()}"
    credibility = 0.75 if raw_text.strip() else 0.35
    return NewsItem(
        title=title,
        summary=summary,
        category=category,
        source_name=source_name,
        source_url=source_url,
        published_at=now,
        credibility=credibility,
    )


def _deduplicate_items(items: list[NewsItem]) -> list[NewsItem]:
    seen: set[str] = set()
    output: list[NewsItem] = []
    for item in items:
        signature = hashlib.sha256(
            f"{item.title.lower()}::{item.summary.lower()}".encode()
        ).hexdigest()
        if signature in seen:
            continue
        seen.add(signature)
        output.append(item)
    return output


def _group_by_category(items: list[NewsItem]) -> dict[str, list[NewsItem]]:
    grouped: dict[str, list[NewsItem]] = {}
    for item in items:
        grouped.setdefault(item.category, []).append(item)
    return grouped


"""Tests for AI news digest domain service."""

from __future__ import annotations

import pytest

from deepagent.domain.news_digest.service import NewsDigestService
from deepagent.memory.knowledge_base import KnowledgeBase
from deepagent.tools.manager import ToolManager


@pytest.mark.asyncio
async def test_news_digest_service_build_markdown() -> None:
    tools = ToolManager()
    tools.register_tool("search_web", "web", lambda query: f"web result: {query}")
    tools.register_tool("search_academic", "academic", lambda query: f"paper result: {query}")

    service = NewsDigestService(tools=tools, knowledge_base=KnowledgeBase())
    digest, markdown = await service.build_markdown_report("AI agent")

    assert digest.report_title
    assert "## 摘要概览" in markdown
    assert "## 风险与不确定性" in markdown
    assert "来源:" in markdown


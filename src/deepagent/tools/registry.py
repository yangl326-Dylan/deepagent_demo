"""Default tool registry bootstrap."""

from __future__ import annotations

from deepagent.tools.manager import ToolManager
from deepagent.tools.news_sources import search_academic, search_web


def register_default_tools(tool_manager: ToolManager) -> None:
    """Register tools used by AI news digest workflow."""
    tool_manager.register_tool(
        name="search_web",
        description="搜索最新网页资讯",
        func=search_web,
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
    )
    tool_manager.register_tool(
        name="search_academic",
        description="搜索最新学术进展",
        func=search_academic,
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
    )


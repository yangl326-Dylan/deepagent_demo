"""Tool registration and execution manager."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

ToolFunc = Callable[..., str] | Callable[..., Awaitable[str]]


@dataclass(frozen=True)
class ToolDefinition:
    """Tool metadata."""

    name: str
    description: str
    parameters: dict[str, object] = field(default_factory=dict)


class ToolManager:
    """Manage tool lifecycle and safe execution."""

    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolDefinition, ToolFunc]] = {}

    def register_tool(
        self,
        name: str,
        description: str,
        func: ToolFunc,
        parameters: dict[str, object] | None = None,
    ) -> None:
        """Register a callable tool."""
        definition = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters or {},
        )
        self._tools[name] = (definition, func)

    def list_tools(self) -> list[ToolDefinition]:
        """List registered tools."""
        return [item[0] for item in self._tools.values()]

    async def execute_tool(self, name: str, **kwargs: object) -> str:
        """Execute tool and return normalized string."""
        if name not in self._tools:
            raise KeyError(f"tool_not_found:{name}")
        _, func = self._tools[name]
        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(**kwargs)
            else:
                result = func(**kwargs)
            return str(result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("tool_execution_failed", extra={"tool_name": name})
            raise RuntimeError(f"tool_execution_failed:{name}") from exc


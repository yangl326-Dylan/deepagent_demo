"""Core DeepAgent orchestrator."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, cast

from deepagent.config.settings import Settings
from deepagent.llm.factory import AsyncChatModel, create_llm
from deepagent.memory.conversation import ConversationMemory
from deepagent.memory.knowledge_base import KnowledgeBase
from deepagent.planning.models import TaskPlan
from deepagent.planning.planner import Planner
from deepagent.reflection.reflector import ReflectionResult, Reflector
from deepagent.tools.manager import ToolFunc, ToolManager
from deepagent.tools.registry import register_default_tools

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeepAgentConfig:
    """DeepAgent runtime configuration."""

    max_retries: int
    rag_top_k: int
    memory_context_items: int

    @classmethod
    def from_settings(cls, settings: Settings) -> DeepAgentConfig:
        return cls(
            max_retries=settings.max_retries,
            rag_top_k=settings.rag_top_k,
            memory_context_items=settings.memory_history,
        )


class DeepAgent:
    """Hybrid orchestrator with planning, tools, RAG and self-correction."""

    def __init__(
        self,
        llm: AsyncChatModel | None = None,
        config: DeepAgentConfig | None = None,
        memory: ConversationMemory | None = None,
        knowledge_base: KnowledgeBase | None = None,
        tools: ToolManager | None = None,
    ) -> None:
        settings = Settings.from_env()
        self.llm: AsyncChatModel = llm or cast(AsyncChatModel, create_llm(settings))
        self.config = config or DeepAgentConfig.from_settings(settings)
        self.memory = memory or ConversationMemory(max_history=settings.memory_history)
        self.knowledge_base = knowledge_base or KnowledgeBase()
        self.tools = tools or ToolManager()
        if not tools:
            register_default_tools(self.tools)
        self.planner = Planner(self.llm)
        self.reflector = Reflector(self.llm)

    def add_tool(
        self,
        name: str,
        description: str,
        func: ToolFunc,
        parameters: dict[str, object] | None = None,
    ) -> None:
        """Register external tool."""
        self.tools.register_tool(
            name=name,
            description=description,
            func=func,
            parameters=parameters,
        )

    async def run(self, input_text: str, return_intermediate: bool = False) -> dict[str, Any]:
        """Execute task with optional one-pass replan/retry."""
        self.memory.add_message("user", input_text)
        plan = await self.planner.create_plan(input_text)
        final_result = ""
        reflection: ReflectionResult | None = None
        last_error: str | None = None

        for attempt in range(self.config.max_retries + 1):
            try:
                final_result = await self._execute_plan(plan)
                reflection = await self.reflector.reflect(input_text, final_result)
                if not self.planner.should_replan(final_result, reflection.success):
                    break
                if attempt >= self.config.max_retries:
                    break
                logger.info(
                    "replan_triggered",
                    extra={"attempt": attempt + 1, "reason": reflection.reason},
                )
                plan = await self.planner.create_plan(
                    f"{input_text}\n改进建议:{reflection.improvement}"
                )
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                if attempt >= self.config.max_retries:
                    raise
                plan = await self.planner.create_plan(
                    f"{input_text}\n执行错误:{last_error}\n请重规划。"
                )
                await asyncio.sleep(0.05)

        self.memory.add_message("assistant", final_result)
        output: dict[str, Any] = {
            "result": final_result,
            "plan": plan.model_dump(),
            "reflection": {
                "success": reflection.success if reflection else not bool(last_error),
                "reason": reflection.reason if reflection else (last_error or ""),
                "improvement": reflection.improvement if reflection else "",
            },
        }
        if return_intermediate:
            output["memory"] = [item.__dict__ for item in self.memory.get_messages()]
        return output

    async def _execute_plan(self, plan: TaskPlan) -> str:
        parts: list[str] = []
        for subtask in plan.subtasks or [plan.description]:
            parts.append(await self._execute_subtask(subtask))
        return "\n\n".join(parts).strip()

    async def _execute_subtask(self, subtask: str) -> str:
        tool_result = await self._maybe_use_tool(subtask)
        rag_context = self._build_rag_context(subtask)
        memory_context = self.memory.render_context(max_items=self.config.memory_context_items)
        prompt = (
            "你是企业级 AI 研究助理。请根据上下文完成子任务。\n"
            f"[历史记忆]\n{memory_context}\n\n"
            f"[RAG 检索]\n{rag_context}\n\n"
            f"[工具结果]\n{tool_result}\n\n"
            f"[子任务]\n{subtask}"
        )
        response = await self.llm.ainvoke(prompt)
        return getattr(response, "content", str(response))

    async def _maybe_use_tool(self, subtask: str) -> str:
        lowered = subtask.lower()
        if "search" in lowered or "检索" in subtask or "资讯" in subtask or "新闻" in subtask:
            try:
                return await self.tools.execute_tool("search_web", query=subtask)
            except Exception as exc:  # noqa: BLE001
                logger.warning("tool_fallback", extra={"error": str(exc)})
                return ""
        if "论文" in subtask or "academic" in lowered:
            try:
                return await self.tools.execute_tool("search_academic", query=subtask)
            except Exception as exc:  # noqa: BLE001
                logger.warning("tool_fallback", extra={"error": str(exc)})
                return ""
        return ""

    def _build_rag_context(self, query: str) -> str:
        docs = self.knowledge_base.retrieve(query=query, top_k=self.config.rag_top_k)
        if not docs:
            return ""
        return "\n".join(f"- {doc.text}" for doc in docs)


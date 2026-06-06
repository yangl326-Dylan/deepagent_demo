"""Integration-like tests for orchestrator loop."""

from __future__ import annotations

import pytest

from deepagent.agents.orchestrator import DeepAgent, DeepAgentConfig
from deepagent.llm.factory import LLMResponse
from deepagent.memory.conversation import ConversationMemory
from deepagent.memory.knowledge_base import KnowledgeBase, KnowledgeDocument
from deepagent.tools.manager import ToolManager


class FakeLLM:
    """Fake LLM that returns deterministic answers."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def ainvoke(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        if "仅返回JSON" in prompt and "字段" in prompt:
            return LLMResponse(
                content='{"task_id":"task_1","description":"demo","subtasks":["搜索AI资讯","结构化总结"],"rationale":"test"}'
            )
        if "请判断以下任务结果是否合格" in prompt:
            return LLMResponse(content='{"success": true, "reason": "ok", "improvement": ""}')
        return LLMResponse(content="structured output with citations")


@pytest.mark.asyncio
async def test_orchestrator_run_with_memory_and_rag() -> None:
    llm = FakeLLM()
    tools = ToolManager()
    tools.register_tool("search_web", "web", lambda query: f"tool:{query}")
    tools.register_tool("search_academic", "academic", lambda query: f"paper:{query}")
    kb = KnowledgeBase()
    kb.load_documents([KnowledgeDocument(doc_id="1", text="AI 资讯 检索", source="local")])
    agent = DeepAgent(
        llm=llm,
        config=DeepAgentConfig(max_retries=1, rag_top_k=2, memory_context_items=8),
        memory=ConversationMemory(max_history=8),
        knowledge_base=kb,
        tools=tools,
    )

    result = await agent.run("获取最新AI资讯并整理成Markdown", return_intermediate=True)

    assert "result" in result
    assert result["reflection"]["success"] is True
    assert len(result["memory"]) >= 2


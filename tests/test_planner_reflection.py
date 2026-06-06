"""Tests for planner and reflection behavior."""

from __future__ import annotations

import pytest

from deepagent.llm.factory import LLMResponse
from deepagent.planning.planner import Planner
from deepagent.reflection.reflector import Reflector


class FakeLLM:
    """Fake LLM returning scripted payloads."""

    def __init__(self, outputs: list[str]) -> None:
        self._outputs = outputs
        self._index = 0

    async def ainvoke(self, prompt: str) -> LLMResponse:  # noqa: ARG002
        if self._index >= len(self._outputs):
            return LLMResponse(content='{"success": true, "reason": "ok", "improvement": ""}')
        output = self._outputs[self._index]
        self._index += 1
        return LLMResponse(content=output)


@pytest.mark.asyncio
async def test_planner_create_plan_json() -> None:
    llm = FakeLLM(
        [
            '{"task_id":"t1","description":"d","subtasks":["s1","s2"],"rationale":"r"}',
        ]
    )
    planner = Planner(llm)
    plan = await planner.create_plan("do")
    assert plan.task_id == "t1"
    assert plan.subtasks == ["s1", "s2"]


@pytest.mark.asyncio
async def test_reflector_parse_json() -> None:
    llm = FakeLLM(
        [
            '{"success": false, "reason": "missing citations", "improvement": "add references"}',
        ]
    )
    reflector = Reflector(llm)
    result = await reflector.reflect("task", "result")
    assert result.success is False
    assert "citations" in result.reason


"""Task planner with JSON-first parsing and fallback."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

from deepagent.llm.factory import AsyncChatModel
from deepagent.planning.models import TaskPlan

logger = logging.getLogger(__name__)


class Planner:
    """Generate and evaluate task plans."""

    def __init__(self, llm: AsyncChatModel) -> None:
        self._llm = llm

    async def create_plan(self, task: str) -> TaskPlan:
        """Create a plan using structured JSON output from LLM."""
        prompt = (
            "请将任务拆分为可执行子任务，仅返回JSON。\n"
            "字段: task_id, description, subtasks, rationale。\n"
            f"任务: {task}"
        )
        try:
            response = await self._llm.ainvoke(prompt)
            payload = _safe_json_load(getattr(response, "content", str(response)))
            plan = TaskPlan.model_validate(payload)
            if not plan.subtasks:
                plan.subtasks = [task]
            return plan
        except Exception as exc:
            logger.warning("planner_fallback", extra={"error": str(exc)})
            return TaskPlan(
                task_id=f"task_{datetime.now(UTC).timestamp()}",
                description=task,
                subtasks=[task],
                rationale="fallback_single_task",
            )

    def should_replan(
        self,
        result: str,
        reflection_success: bool,
        error: str | None = None,
    ) -> bool:
        """Decide whether to run a replan retry."""
        if error:
            return True
        if not reflection_success:
            return True
        lowered = result.lower()
        return "失败" in result or "error" in lowered


def _safe_json_load(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "", 1).strip()
    return json.loads(cleaned)


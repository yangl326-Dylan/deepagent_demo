"""Self-reflection and quality gate module."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from deepagent.llm.factory import AsyncChatModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReflectionResult:
    """Result of reflection."""

    success: bool
    reason: str
    improvement: str


class Reflector:
    """Evaluate execution result and provide correction guidance."""

    def __init__(self, llm: AsyncChatModel) -> None:
        self._llm = llm

    async def reflect(self, task: str, result: str) -> ReflectionResult:
        """Run quality check using LLM JSON response with safe fallback."""
        prompt = (
            "请判断以下任务结果是否合格，仅返回JSON: "
            '{"success": bool, "reason": str, "improvement": str}\n'
            f"任务: {task}\n结果:\n{result}"
        )
        try:
            response = await self._llm.ainvoke(prompt)
            payload = _safe_json_load(getattr(response, "content", str(response)))
            return ReflectionResult(
                success=bool(payload.get("success", True)),
                reason=str(payload.get("reason", "")),
                improvement=str(payload.get("improvement", "")),
            )
        except Exception as exc:
            logger.warning("reflection_fallback", extra={"error": str(exc)})
            return ReflectionResult(success=True, reason="fallback", improvement="")


def _safe_json_load(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "", 1).strip()
    return json.loads(cleaned)


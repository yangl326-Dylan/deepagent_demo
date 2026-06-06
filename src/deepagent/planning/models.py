"""Planning models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TaskPlan(BaseModel):
    """Structured task plan."""

    task_id: str = Field(description="Unique task id")
    description: str = Field(description="Task summary")
    subtasks: list[str] = Field(default_factory=list)
    rationale: str = Field(default="")


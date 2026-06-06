"""LLM factory and protocol helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

from langchain_openai import ChatOpenAI

from deepagent.config.settings import Settings


@runtime_checkable
class AsyncChatModel(Protocol):
    """Minimal async chat interface used by orchestrator."""

    async def ainvoke(self, prompt: str) -> object:  # pragma: no cover - protocol signature
        """Invoke LLM asynchronously."""


@dataclass(frozen=True)
class LLMResponse:
    """Generic response object for tests and adapters."""

    content: str


def create_llm(settings: Settings) -> ChatOpenAI:
    """Create chat model from settings."""
    return cast(
        ChatOpenAI,
        ChatOpenAI(
            model=settings.minimax_model,
            temperature=settings.temperature,
            model_kwargs={"max_tokens": settings.max_tokens, "top_p": 0.9},
            api_key=cast(Any, settings.minimax_api_key),
            base_url=settings.minimax_base_url,
        ),
    )


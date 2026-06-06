"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Runtime settings for DeepAgent."""

    minimax_api_key: str
    minimax_base_url: str
    minimax_model: str
    temperature: float
    max_tokens: int
    memory_history: int
    max_retries: int
    rag_top_k: int

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from environment variables."""
        return cls(
            minimax_api_key=os.getenv("MINIMAX_API_KEY", ""),
            minimax_base_url=os.getenv("MINIMAX_BASE_URL", "https://api.minimax.chat/v1"),
            minimax_model=os.getenv("MINIMAX_MODEL", "MiniMax-Text-01"),
            temperature=float(os.getenv("TUTOR_TEMPERATURE", "0.35")),
            max_tokens=int(os.getenv("TUTOR_MAX_TOKENS", "1536")),
            memory_history=int(os.getenv("TUTOR_MEMORY_HISTORY", "12")),
            max_retries=int(os.getenv("DEEPAGENT_MAX_RETRIES", "1")),
            rag_top_k=int(os.getenv("DEEPAGENT_RAG_TOP_K", "4")),
        )


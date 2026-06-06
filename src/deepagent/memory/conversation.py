"""Conversation memory for short-term context."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MemoryMessage:
    """A typed memory message entry."""

    role: str
    content: str


@dataclass
class ConversationMemory:
    """Bounded in-memory conversation history."""

    max_history: int = 12
    _messages: list[MemoryMessage] = field(default_factory=list)

    def add_message(self, role: str, content: str) -> None:
        """Append message and trim history window."""
        self._messages.append(MemoryMessage(role=role, content=content))
        if len(self._messages) > self.max_history:
            self._messages = self._messages[-self.max_history :]

    def get_messages(self) -> list[MemoryMessage]:
        """Get all retained messages."""
        return list(self._messages)

    def render_context(self, max_items: int | None = None) -> str:
        """Render memory context as plain text."""
        messages = self._messages if max_items is None else self._messages[-max_items:]
        if not messages:
            return ""
        return "\n".join(f"{item.role}: {item.content}" for item in messages)

    def clear(self) -> None:
        """Clear all history."""
        self._messages.clear()


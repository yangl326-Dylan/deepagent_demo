"""Simple RAG knowledge base implementation."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class KnowledgeDocument:
    """A searchable document chunk."""

    doc_id: str
    text: str
    source: str = ""


class KnowledgeBase:
    """Naive token-overlap retriever with deterministic behavior."""

    def __init__(self) -> None:
        self._docs: list[KnowledgeDocument] = []

    def load_documents(self, documents: list[KnowledgeDocument]) -> None:
        """Replace existing documents."""
        self._docs = list(documents)

    def add_documents(self, documents: list[KnowledgeDocument]) -> None:
        """Append documents to the store."""
        self._docs.extend(documents)

    def retrieve(self, query: str, top_k: int = 4) -> list[KnowledgeDocument]:
        """Retrieve documents by token overlap score."""
        if not self._docs:
            return []
        tokens = _tokenize(query)
        scored: list[tuple[int, KnowledgeDocument]] = []
        for doc in self._docs:
            score = len(tokens.intersection(_tokenize(doc.text)))
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]


def _tokenize(text: str) -> set[str]:
    return {token for token in re.split(r"\W+", text.lower()) if token}


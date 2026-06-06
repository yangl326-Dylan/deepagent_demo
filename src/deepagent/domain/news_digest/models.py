"""Domain models for AI news digest."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field


class NewsItem(BaseModel):
    """One structured news item."""

    title: str
    summary: str
    category: str
    source_name: str
    source_url: str
    published_at: str = Field(description="ISO-8601 datetime string")
    credibility: float = Field(ge=0.0, le=1.0)


class NewsDigest(BaseModel):
    """Structured digest output."""

    report_title: str
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    highlights: list[str]
    sections: dict[str, list[NewsItem]]
    uncertainty: list[str]


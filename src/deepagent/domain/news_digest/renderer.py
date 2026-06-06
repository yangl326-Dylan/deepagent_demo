"""Markdown rendering for structured AI news digest."""

from __future__ import annotations

from deepagent.domain.news_digest.models import NewsDigest


def render_news_digest_markdown(digest: NewsDigest) -> str:
    """Render digest object into markdown."""
    lines: list[str] = [f"# {digest.report_title}", "", f"- 生成时间: {digest.generated_at}", ""]
    lines.append("## 摘要概览")
    for item in digest.highlights:
        lines.append(f"- {item}")
    lines.append("")
    for section, entries in digest.sections.items():
        lines.append(f"## {section}")
        for entry in entries:
            lines.append(f"### {entry.title}")
            lines.append(f"- 摘要: {entry.summary}")
            lines.append(f"- 分类: {entry.category}")
            lines.append(f"- 来源: [{entry.source_name}]({entry.source_url})")
            lines.append(f"- 发布时间: {entry.published_at}")
            lines.append(f"- 可信度: {entry.credibility:.2f}")
            lines.append("")
    lines.append("## 风险与不确定性")
    for risk in digest.uncertainty:
        lines.append(f"- {risk}")
    return "\n".join(lines).strip() + "\n"


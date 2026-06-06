"""CLI entry for DeepAgent news digest workflow."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from deepagent.agents.orchestrator import DeepAgent
from deepagent.domain.news_digest.service import NewsDigestService


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )


async def _run(query: str, output_path: Path | None) -> str:
    agent = DeepAgent()
    service = NewsDigestService(tools=agent.tools, knowledge_base=agent.knowledge_base)
    digest, markdown_text = await service.build_markdown_report(query=query)
    reflection = await agent.reflector.reflect(query, markdown_text)
    if not reflection.success:
        result = await agent.run(
            f"{query}\n请根据以下改进建议重写报告: {reflection.improvement}",
            return_intermediate=False,
        )
        markdown_text = result["result"]
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(markdown_text, encoding="utf-8")
    agent.memory.add_message("assistant", markdown_text)
    _ = digest
    return markdown_text


def main() -> None:
    """CLI main function."""
    _configure_logging()
    parser = argparse.ArgumentParser(description="DeepAgent AI 资讯结构化 Markdown 生成器")
    parser.add_argument(
        "--query",
        default="获取最新的科技AI资讯并整理成结构化条理清晰的Markdown文档",
        help="任务描述",
    )
    parser.add_argument("--output", default="outputs/ai_news_digest.md", help="输出文件路径")
    args = parser.parse_args()
    text = asyncio.run(_run(query=args.query, output_path=Path(args.output)))
    print(text)


if __name__ == "__main__":
    main()


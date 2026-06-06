"""Smoke tests for the modular CLI entry."""

from __future__ import annotations

import inspect

from deepagent.agents.orchestrator import DeepAgent
from deepagent.cli.main import main


def test_orchestrator_run_is_async() -> None:
    """Ensure orchestrator async entry remains available."""
    assert inspect.iscoroutinefunction(DeepAgent.run)


def test_cli_main_is_callable() -> None:
    """Ensure CLI module exposes synchronous main function."""
    assert inspect.isfunction(main)


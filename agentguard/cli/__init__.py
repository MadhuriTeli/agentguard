"""Command-line interface for AgentGuard (``agentguard`` entry point)."""

from agentguard.cli import ci, demo, idempotency, run, runs, serve  # noqa: F401  (register commands)
from agentguard.cli._app import app

__all__ = ["app"]

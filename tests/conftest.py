"""Shared fixtures. Every test gets an isolated database and the repo's eval suites."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AGENTGUARD_EVALS_DIR", str(REPO_ROOT / "evals"))
    monkeypatch.setenv("AGENTGUARD_DB", str(tmp_path / "agentguard.db"))
    monkeypatch.delenv("AGENTGUARD_API_TOKEN", raising=False)
    monkeypatch.delenv("AGENTGUARD_READONLY", raising=False)


@pytest.fixture(scope="session")
def desk_runs():
    """Full support_desk suite runs per variant (deterministic, ~50ms each)."""
    from agentguard.evaluation import RunOptions
    from agentguard.evaluation.service import run_agent_suites

    def run(variant: str, **kw):
        return run_agent_suites(
            "support_desk",
            RunOptions(judge="offline", agent_options={"variant": variant}, label=variant, **kw),
        )

    cache: dict[str, object] = {}

    def get(variant: str):
        if variant not in cache:
            cache[variant] = run(variant)
        return cache[variant]

    return get

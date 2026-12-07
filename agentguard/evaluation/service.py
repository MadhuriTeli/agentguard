"""High-level entry points shared by the CLI, the demo and the API."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from agentguard.core.harness import HarnessResult
from agentguard.evaluation.models import EvalCase, EvalSuite, load_suites
from agentguard.evaluation.runner import RunOptions, SuiteRunner, evals_root
from agentguard.evaluation.suite_run import SuiteRun
from agentguard.evaluation.targets import AgentTarget, TargetError, get_target


def resolve_suites_path(target: AgentTarget, suites: Path | None) -> Path:
    """An explicit path wins; otherwise the target's conventional ``evals/<subdir>``."""
    if suites is not None:
        return suites
    if target.evals_subdir is None:
        raise TargetError(
            f"Target {target.name!r} has no default eval suites; pass a suites path explicitly"
        )
    return evals_root() / target.evals_subdir


def run_agent_suites(
    agent: str,
    options: RunOptions | None = None,
    *,
    suites: Path | None = None,
    tools: str | None = None,
    on_result: Callable[[EvalSuite, EvalCase, HarnessResult], None] | None = None,
) -> SuiteRun:
    """Resolve ``agent`` (a registered target or ``module:Class``), load its suites, run them."""
    target = get_target(agent, tools)
    loaded = load_suites(resolve_suites_path(target, suites))
    return SuiteRunner(target, options or RunOptions(), on_result=on_result).run(loaded)


def load_suite_run_file(path: Path) -> SuiteRun:
    """Load a :class:`SuiteRun` previously written with ``SuiteRun.to_dict``."""
    try:
        return SuiteRun.from_dict(json.loads(path.read_text()))
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        raise ValueError(f"Cannot load suite run from {path}: {exc}") from exc

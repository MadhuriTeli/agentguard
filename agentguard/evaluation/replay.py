"""Replay a *stored* run against a (possibly patched) agent.

A persisted run carries everything needed to reproduce it: the input, the contract,
the expectations and the exact faults that were injected. :func:`replay_stored_run`
rebuilds the agent from its target, applies the recorded fault schedule and
re-evaluates with the same evaluators — answering "does my fix actually resolve
that failure, under the very conditions that caused it?".
"""

from __future__ import annotations

from typing import Any

from agentguard.contracts.schema import Contract
from agentguard.core.harness import HarnessResult
from agentguard.core.replay import Alignment, ReplayResult, ReplaySession
from agentguard.evaluation.models import EvalCase, Expectation
from agentguard.evaluation.runner import RunOptions, SuiteRunner
from agentguard.evaluation.targets import AgentTarget


def replay_stored_run(
    original: HarnessResult,
    target: AgentTarget,
    *,
    agent_options: dict[str, Any] | None = None,
    judge: str | None = None,
    alignment: Alignment = "tool",
) -> ReplayResult:
    """Replay ``original`` against ``target``.

    ``agent_options`` are merged over the options the original run used, so
    ``{"variant": "resilient"}`` replays a failing ``naive_retry`` run against the fix
    while everything else (input, faults, contract) stays identical. With no overrides
    the replay uses the original options and should reproduce the run exactly.
    """
    meta = original.meta
    merged_options = {**(meta.get("agent_options") or {}), **(agent_options or {})}
    contract = Contract.model_validate(meta["contract"]) if meta.get("contract") else None
    case = EvalCase(
        id=str(meta.get("case_id") or original.trajectory.scenario_name),
        input=str(meta.get("input") or original.trajectory.initial_input),
        expect=Expectation.model_validate(meta.get("expect") or {}),
        contract=contract,
        max_steps=int(meta.get("max_steps") or 12),
        permissions=list(meta["permissions"]) if meta.get("permissions") is not None else None,
    )
    runner = SuiteRunner(
        target, RunOptions(judge=judge if judge is not None else str(meta.get("judge") or "none"))
    )
    session = ReplaySession(
        agent=target.build_agent(**merged_options),
        tools=target.build_tools(),
        contract=contract,
        evaluators=runner.build_evaluators(case),
        alignment=alignment,
        is_done=target.is_done,
        max_steps=case.max_steps,
        on_violation=target.on_violation,
        capture_exceptions=target.capture_exceptions,
        capabilities=target.capabilities,
        permissions=runner.permissions_for(case),
        dry_run=bool(meta.get("dry_run")),
    )
    return session.replay(original)

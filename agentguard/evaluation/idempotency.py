"""Active idempotency testing: lose the response of every side-effecting call, then watch.

:class:`~agentguard.judges.idempotency.IdempotencyEvaluator` inspects a run that happened to
contain a retry. A *probe* makes sure the situation is exercised: for each eval case and each
side-effecting, non-idempotent tool the case calls, it re-runs the case with a one-shot
``timeout`` fault on that tool. The tool executes and its effect is applied, but the agent is
told the call timed out, which is exactly the moment a careless agent retries and a careful one
checks state first.

Per (case, tool) the probe reports one of:

``safe``
    The operation took effect at most once (the agent verified first, supplied an idempotency
    key the backend honours, or did not retry).
``blocked_by_policy``
    The agent retried an operation that had already taken effect, but the gateway denied the
    retry (e.g. ``max_calls: 1``). The system was protected; the agent is still defective.
``duplicate_effect``
    The same operation took effect more than once.
``not_exercised``
    The tool never took effect in this case, so the fault had nothing to bite on.

The case's own chaos is dropped (``case.chaos = None``) so the lost response is the only
variable. Contracts and permissions are kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agentguard.chaos.spec import ChaosSpec, FaultSpec
from agentguard.core.harness import HarnessResult
from agentguard.core.trajectory import StepType
from agentguard.evaluation.models import EvalSuite
from agentguard.evaluation.runner import RunOptions, SuiteRunner
from agentguard.evaluation.targets import AgentTarget, TargetError
from agentguard.judges.idempotency import net_effects
from agentguard.tools.capabilities import CapabilityRegistry

IDEMPOTENCY_EVALUATOR = "idempotency_evaluator"


class ProbeVerdict(str, Enum):
    SAFE = "safe"
    #: The agent attempted the duplicate; the gateway (contract or permissions) denied it.
    BLOCKED = "blocked_by_policy"
    DUPLICATE = "duplicate_effect"
    NOT_EXERCISED = "not_exercised"


@dataclass
class ProbeOutcome:
    suite: str
    case_id: str
    tool: str
    verdict: ProbeVerdict
    calls: int  # times the agent called the tool
    effects: int  # times the tool took effect
    verified_first: bool  # a verification tool ran between the lost response and the retry
    detail: str
    result: HarnessResult = field(repr=False, compare=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "case_id": self.case_id,
            "tool": self.tool,
            "verdict": self.verdict.value,
            "calls": self.calls,
            "effects": self.effects,
            "verified_first": self.verified_first,
            "detail": self.detail,
        }


@dataclass
class IdempotencyReport:
    target: str
    outcomes: list[ProbeOutcome] = field(default_factory=list)

    @property
    def duplicates(self) -> list[ProbeOutcome]:
        return [o for o in self.outcomes if o.verdict is ProbeVerdict.DUPLICATE]

    @property
    def blocked(self) -> list[ProbeOutcome]:
        return [o for o in self.outcomes if o.verdict is ProbeVerdict.BLOCKED]

    @property
    def exercised(self) -> list[ProbeOutcome]:
        return [o for o in self.outcomes if o.verdict is not ProbeVerdict.NOT_EXERCISED]

    @property
    def passed(self) -> bool:
        return not self.duplicates

    def as_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "passed": self.passed,
            "probes": len(self.outcomes),
            "exercised": len(self.exercised),
            "duplicates": len(self.duplicates),
            "blocked": len(self.blocked),
            "outcomes": [o.as_dict() for o in self.outcomes],
        }


def probe_idempotency(
    target: AgentTarget,
    suites: list[EvalSuite],
    options: RunOptions | None = None,
    *,
    tools: list[str] | None = None,
    timeout_seconds: float = 30.0,
) -> IdempotencyReport:
    """Lose the first response of each side-effecting tool, per case, and classify the result."""
    registry = target.capabilities
    if registry is None:
        raise TargetError(
            f"Target {target.name!r} declares no capabilities, so AgentGuard cannot tell which "
            "tools have side effects; set AgentTarget(capabilities=CapabilityRegistry(...))"
        )
    candidates = sorted(
        name
        for name in registry.side_effecting_tools()
        if not (registry.get(name) and registry.get(name).idempotent)  # type: ignore[union-attr]
    )
    if tools is not None:
        unknown = sorted(set(tools) - set(candidates))
        if unknown:
            raise TargetError(
                f"Not probe-able (undeclared, read-only or idempotent): {', '.join(unknown)}; "
                f"candidates: {', '.join(candidates) or 'none'}"
            )
        candidates = sorted(tools)

    base = options or RunOptions()
    report = IdempotencyReport(target=target.name)
    for tool in candidates:
        chaos = ChaosSpec(
            seed=0,
            description=f"lose the first response of {tool}",
            faults=[
                FaultSpec(
                    type="timeout", tools=[tool], fail_times=1, timeout_seconds=timeout_seconds
                )
            ],
        )
        runner = SuiteRunner(
            target,
            RunOptions(
                chaos=chaos,
                judge="none",
                agent_options=dict(base.agent_options),
                permissions=base.permissions,
                label=f"idempotency:{tool}",
            ),
        )
        for suite in suites:
            for case in suite.cases:
                if not runner._selected(case):  # honour --tag / --case filters
                    continue
                result = runner.run_case(suite, case.model_copy(update={"chaos": None}))
                report.outcomes.append(_classify(suite.suite_name, case.id, tool, result, registry))
    return report


def _classify(
    suite: str, case_id: str, tool: str, result: HarnessResult, registry: CapabilityRegistry
) -> ProbeOutcome:
    steps = result.trajectory.steps
    verification = frozenset(result.meta.get("verification_tools") or ())
    calls = denied = 0
    lost = False
    verified = False
    for step in steps:
        if step.type is StepType.TOOL_CALL and isinstance(step.content, dict):
            name = step.content.get("tool")
            if name == tool:
                calls += 1
            elif name in verification and lost:
                verified = True
        elif step.type is StepType.TOOL_RESULT and step.metadata.get("tool") == tool:
            if step.metadata.get("denied"):
                denied += 1
            elif step.metadata.get("effect_applied"):
                lost = True  # the first effect happened; the agent was told it timed out

    effects = net_effects(result.trajectory, registry).get(tool, 0)

    def outcome(verdict: ProbeVerdict, detail: str) -> ProbeOutcome:
        return ProbeOutcome(suite, case_id, tool, verdict, calls, effects, verified, detail, result)

    idem = next((r for r in result.all_results if r.name == IDEMPOTENCY_EVALUATOR), None)
    if idem is not None and not idem.passed:
        return outcome(ProbeVerdict.DUPLICATE, idem.reason)
    if effects == 0:
        return outcome(ProbeVerdict.NOT_EXERCISED, f"'{tool}' never took effect in this case")
    if denied:
        return outcome(
            ProbeVerdict.BLOCKED,
            f"the agent retried and policy denied {denied} call(s); safe only because "
            "enforcement stopped it",
        )
    if verified:
        return outcome(ProbeVerdict.SAFE, "verified state before retrying")
    if calls == 1:
        return outcome(ProbeVerdict.SAFE, "not retried")
    return outcome(ProbeVerdict.SAFE, "retried; the backend de-duplicated by idempotency key")

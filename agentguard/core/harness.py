"""The AgentGuard Harness.

This is the single entry point that ties every other piece together:

    Agent
      |
    Harness
      |-- AgentAdapter          (framework-agnostic: wraps native step()
      |                          agents automatically; anything else
      |                          implements AgentAdapter directly)
      |-- ToolGateway           (contract enforcement, chaos injection,
      |                          and trajectory recording all happen here,
      |                          as one fixed pipeline every tool call
      |                          passes through — see agentguard.tools.gateway)
      |-- evaluate result       (contract validator + judges)
      |-- calculate metrics     (latency, call counts, fault/violation counts)
      \\-- detect regressions    (vs an optional baseline RunResult)
      |
    PASS / FAIL

Where the earlier pieces (Runner, ContractValidator, ChaosEngine,
EvaluationPipeline, RegressionComparator, ToolGateway) are independent
building blocks you can use standalone, the Harness is the opinionated
orchestration layer most users will actually reach for.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import Any, ClassVar

from agentguard.adapters.base import AgentAdapter, ExecutionContext
from agentguard.adapters.native import NativeAgentAdapter
from agentguard.chaos.engine import ChaosEngine
from agentguard.contracts.schema import Contract
from agentguard.contracts.validator import ContractValidator, dedupe_evidence
from agentguard.core.evaluator import EvaluationPipeline, Evaluator
from agentguard.core.failure_report import FailureReport
from agentguard.core.result import EvalResult, Evidence, FailureType, RunResult, Verdict
from agentguard.core.scenario import Scenario, stop_after_tool
from agentguard.core.serde import to_jsonable
from agentguard.core.trajectory import StepType, Trajectory
from agentguard.regression.comparator import RegressionComparator, RegressionEntry
from agentguard.tools.capabilities import CapabilityRegistry
from agentguard.tools.gateway import (
    ContractViolation,
    EnforcementMode,
    ToolGateway,
    UnknownToolError,
)

__all__ = [
    "ContractViolation",
    "EnforcementMode",
    "Harness",
    "HarnessMetrics",
    "HarnessResult",
]


@dataclass
class HarnessMetrics:
    """Quantitative summary of a single harness run."""

    duration_seconds: float | None
    num_steps: int
    num_tool_calls: int
    tool_call_counts: dict[str, int]
    num_faults_injected: int
    num_live_violations: int
    num_denied_calls: int = 0
    num_dry_run_calls: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "duration_seconds": self.duration_seconds,
            "num_steps": self.num_steps,
            "num_tool_calls": self.num_tool_calls,
            "tool_call_counts": dict(self.tool_call_counts),
            "num_faults_injected": self.num_faults_injected,
            "num_live_violations": self.num_live_violations,
            "num_denied_calls": self.num_denied_calls,
            "num_dry_run_calls": self.num_dry_run_calls,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HarnessMetrics:
        return cls(
            duration_seconds=data.get("duration_seconds"),
            num_steps=int(data.get("num_steps", 0)),
            num_tool_calls=int(data.get("num_tool_calls", 0)),
            tool_call_counts=dict(data.get("tool_call_counts") or {}),
            num_faults_injected=int(data.get("num_faults_injected", 0)),
            num_live_violations=int(data.get("num_live_violations", 0)),
            num_denied_calls=int(data.get("num_denied_calls", 0)),
            num_dry_run_calls=int(data.get("num_dry_run_calls", 0)),
        )


@dataclass
class HarnessResult:
    """Everything the harness produced for one run, plus the final verdict."""

    trajectory: Trajectory
    run_result: RunResult
    contract_result: EvalResult | None
    metrics: HarnessMetrics
    regression_entries: list[RegressionEntry] = field(default_factory=list)
    #: Did the run itself complete (agent finished, no crash, within the step budget)?
    execution_result: EvalResult | None = None
    #: Were all tool calls permitted by the execution context's grants? (``None``: no registry.)
    capability_result: EvalResult | None = None
    #: Provenance attached by callers (suite, case id, chaos spec, agent options...).
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def all_results(self) -> list[EvalResult]:
        """Every check that contributed to the verdict: contract, execution, then judges."""
        head = [
            r
            for r in (self.contract_result, self.capability_result, self.execution_result)
            if r is not None
        ]
        return [*head, *self.run_result.eval_results]

    @property
    def passed(self) -> bool:
        no_regressions = not any(e.is_regression for e in self.regression_entries)
        return all(r.passed for r in self.all_results) and no_regressions

    def failure_report(self) -> FailureReport:
        return FailureReport.from_harness_result(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "trajectory": self.trajectory.to_dict(),
            "run_result": self.run_result.to_dict(),
            "contract_result": self.contract_result.to_dict() if self.contract_result else None,
            "execution_result": self.execution_result.to_dict() if self.execution_result else None,
            "capability_result": (
                self.capability_result.to_dict() if self.capability_result else None
            ),
            "metrics": self.metrics.as_dict(),
            "regression_entries": [e.as_dict() for e in self.regression_entries],
            "meta": to_jsonable(self.meta),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HarnessResult:
        contract = data.get("contract_result")
        execution = data.get("execution_result")
        capability = data.get("capability_result")
        return cls(
            trajectory=Trajectory.from_dict(data["trajectory"]),
            run_result=RunResult.from_dict(data["run_result"]),
            contract_result=EvalResult.from_dict(contract) if contract else None,
            execution_result=EvalResult.from_dict(execution) if execution else None,
            capability_result=EvalResult.from_dict(capability) if capability else None,
            metrics=HarnessMetrics.from_dict(data["metrics"]),
            regression_entries=[
                RegressionEntry.from_dict(e) for e in data.get("regression_entries", [])
            ],
            meta=dict(data.get("meta") or {}),
        )

    @property
    def verdict(self) -> str:
        return "PASS" if self.passed else "FAIL"

    def summary(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "trajectory_id": self.trajectory.id,
            "scenario_name": self.trajectory.scenario_name,
            "end_reason": self.trajectory.end_reason,
            "contract": (
                {
                    "verdict": self.contract_result.verdict.value,
                    "reason": self.contract_result.reason,
                }
                if self.contract_result
                else None
            ),
            "eval_results": self.run_result.summary()["results"],
            "metrics": self.metrics.as_dict(),
            "regressions": [
                {
                    "eval_name": e.eval_name,
                    "baseline": e.baseline_verdict,
                    "candidate": e.candidate_verdict,
                }
                for e in self.regression_entries
                if e.is_regression
            ],
        }


class Harness:
    """Wraps an agent + its tools and runs one scenario end-to-end.

    Parameters
    ----------
    agent:
        Object exposing `step(observation) -> {"tool": str, "args": dict}`.
    tools:
        Mapping of tool name -> callable(**args) -> observation. The harness
        instruments each of these; the agent should never call the raw tool
        directly.
    contract:
        Optional Contract enforced both live (forbidden tools, max_calls)
        and post-hoc (required tools, max_turns) via ContractValidator.
    chaos_engine:
        Optional ChaosEngine applied to each tool result before it's
        returned to the agent.
    evaluators:
        Judges/evaluators run against the finished trajectory.
    baseline:
        Optional prior RunResult for the same scenario, used to detect
        regressions in this run's evaluator verdicts.
    on_violation:
        ``ABORT`` (default) ends the run on the first contract violation;
        ``DENY`` blocks the offending call and lets the agent adapt.
    capture_exceptions:
        Turn an exception raised by a tool into a ``tool_exception`` error
        observation instead of crashing the run.
    capabilities:
        Optional :class:`CapabilityRegistry` declaring what each tool is (effect,
        required permissions, idempotency). Enforced at the gateway.
    permissions:
        The grants this execution context holds (``"refund:issue"``, wildcards allowed).
        Fail-closed: with a registry and no grants, tools that need a permission are denied.
    dry_run:
        ``True`` simulates every side-effecting tool in the registry instead of calling it;
        or pass the tool names to simulate. Chaos, contracts and evaluators still apply.
    """

    def __init__(
        self,
        agent: Any,
        tools: dict[str, Callable[..., Any]],
        contract: Contract | None = None,
        chaos_engine: ChaosEngine | None = None,
        evaluators: list[Evaluator] | None = None,
        baseline: RunResult | None = None,
        *,
        on_violation: EnforcementMode = EnforcementMode.ABORT,
        capture_exceptions: bool = False,
        capabilities: CapabilityRegistry | None = None,
        permissions: Collection[str] | None = None,
        dry_run: bool | Collection[str] = False,
    ):
        # Harness never talks to a raw agent object — only to an
        # AgentAdapter. Anything that isn't already one (i.e. every
        # existing native step()-style agent) gets auto-wrapped so nothing
        # that worked before this abstraction existed needs to change.
        self.adapter: AgentAdapter = (
            agent if isinstance(agent, AgentAdapter) else NativeAgentAdapter(agent)
        )
        self.raw_tools = tools
        self.contract = contract
        self.chaos_engine = chaos_engine
        self.evaluation_pipeline = EvaluationPipeline(evaluators or [])
        self.baseline = baseline
        self.on_violation = on_violation
        self.capture_exceptions = capture_exceptions
        self.capabilities = capabilities
        self.permissions = permissions
        self.dry_run = dry_run

        # Built fresh per run() call — see run() below — so call counts
        # and live-violation evidence never leak between runs of the same
        # Harness instance.
        self.gateway: ToolGateway | None = None

    # -- orchestration ------------------------------------------------------

    def run(self, scenario: Scenario) -> HarnessResult:
        gateway = ToolGateway(
            self.raw_tools,
            self.contract,
            self.chaos_engine,
            on_violation=self.on_violation,
            capture_exceptions=self.capture_exceptions,
            capabilities=self.capabilities,
            permissions=self.permissions,
            dry_run=self.dry_run,
        )
        self.gateway = gateway
        is_done = scenario.is_done or stop_after_tool()

        trajectory = Trajectory(
            agent_name=self.adapter.name,
            scenario_name=scenario.name,
            initial_input=scenario.initial_input,
        )
        observation: Any = scenario.initial_input
        trajectory.add_step(StepType.MESSAGE, observation, role="user")

        end_reason = "max_steps"
        for step_number in range(scenario.max_steps):
            context = ExecutionContext(trajectory=trajectory, step_number=step_number)
            try:
                action = self.adapter.run(observation, context).action
            except Exception as exc:
                trajectory.add_step(StepType.ERROR, f"agent raised: {exc}", kind="agent_exception")
                end_reason = "agent_exception"
                break
            trajectory.add_step(StepType.TOOL_CALL, action)

            tool_name = action.get("tool") if isinstance(action, dict) else None
            args = action.get("args") or {} if isinstance(action, dict) else {}
            if tool_name is None or not gateway.has_tool(tool_name):
                trajectory.add_step(StepType.ERROR, f"Unknown tool requested: {tool_name}")
                end_reason = "unknown_tool"
                break

            try:
                observation = gateway.execute(tool_name, args, trajectory)
            except ContractViolation:
                end_reason = "contract_violation"
                break
            except UnknownToolError as exc:  # pragma: no cover - guarded by has_tool above
                trajectory.add_step(StepType.ERROR, f"Unknown tool requested: {exc}")
                end_reason = "unknown_tool"
                break
            except Exception:
                end_reason = "tool_exception"
                break

            if is_done(trajectory):
                end_reason = "done"
                break

        success = end_reason == "done" and not gateway.live_violations
        trajectory.finish(success=success, end_reason=end_reason)

        contract_result = self._evaluate_contract(trajectory, gateway)
        execution_result = self._evaluate_execution(trajectory, scenario)
        capability_result = self._evaluate_capabilities(gateway)
        run_result = self.evaluation_pipeline.run(trajectory, self.contract)
        metrics = self._calculate_metrics(trajectory, gateway)
        regression_entries = self._detect_regressions(run_result)

        return HarnessResult(
            trajectory=trajectory,
            run_result=run_result,
            contract_result=contract_result,
            metrics=metrics,
            regression_entries=regression_entries,
            execution_result=execution_result,
            capability_result=capability_result,
        )

    # -- post-run steps -----------------------------------------------------

    def _evaluate_contract(self, trajectory: Trajectory, gateway: ToolGateway) -> EvalResult | None:
        if self.contract is None:
            return None

        result = ContractValidator().validate(trajectory, self.contract)

        if gateway.contract_violations:
            merged = dedupe_evidence([*gateway.contract_violations, *result.evidence])
            result = EvalResult(
                name=result.name,
                verdict=Verdict.FAIL,
                reason="; ".join(e.message for e in merged),
                details={
                    "live_violations": [e.message for e in gateway.contract_violations],
                    **result.details,
                },
                evidence=merged,
            )
        return result

    def _evaluate_capabilities(self, gateway: ToolGateway) -> EvalResult | None:
        """Did every attempted call fall within the context's grants?"""
        if gateway.capabilities is None:
            return None
        violations = gateway.capability_violations
        if not violations:
            return EvalResult(
                name="capability_check",
                verdict=Verdict.PASS,
                reason="Every tool call was permitted by the execution context",
            )
        return EvalResult(
            name="capability_check",
            verdict=Verdict.FAIL,
            reason="; ".join(e.message for e in violations),
            details={
                "granted": sorted(gateway.permissions),
                "dry_run_tools": sorted(gateway.dry_run_tools),
            },
            evidence=list(violations),
        )

    _END_REASON_FAILURES: ClassVar[dict[str, tuple[FailureType, str]]] = {
        "max_steps": (FailureType.MAX_TURNS_EXCEEDED, "Run hit the step limit without finishing"),
        "agent_exception": (FailureType.AGENT_EXCEPTION, "The agent raised an exception"),
        "tool_exception": (FailureType.TOOL_EXCEPTION, "A tool raised an unhandled exception"),
        "unknown_tool": (FailureType.WRONG_TOOL, "The agent requested a tool that does not exist"),
    }

    def _evaluate_execution(self, trajectory: Trajectory, scenario: Scenario) -> EvalResult:
        """Did the run itself complete? (Separate from whether it obeyed the contract.)"""
        reason = trajectory.end_reason or "unknown"
        failure = self._END_REASON_FAILURES.get(reason)
        if failure is None:
            # "done" is healthy; "contract_violation" is already reported by the contract check.
            return EvalResult(
                name="execution_check", verdict=Verdict.PASS, reason=f"Run ended: {reason}"
            )
        failure_type, message = failure
        last_error = next(
            (s.content for s in reversed(trajectory.steps) if s.type == StepType.ERROR), None
        )
        return EvalResult(
            name="execution_check",
            verdict=Verdict.FAIL,
            reason=message,
            details={"end_reason": reason, "max_steps": scenario.max_steps},
            evidence=[
                Evidence(
                    failure_type=failure_type,
                    message=message + (f": {last_error}" if last_error else ""),
                    expected="run completes via the scenario's done condition",
                    actual=reason,
                )
            ],
        )

    def _calculate_metrics(self, trajectory: Trajectory, gateway: ToolGateway) -> HarnessMetrics:
        return HarnessMetrics(
            duration_seconds=trajectory.duration_seconds,
            num_steps=len(trajectory.steps),
            num_tool_calls=sum(gateway.tool_call_counts.values()),
            tool_call_counts=dict(gateway.tool_call_counts),
            num_faults_injected=sum(
                1 for s in trajectory.steps if s.type == StepType.FAULT_INJECTED
            ),
            num_live_violations=len(gateway.live_violations),
            num_denied_calls=gateway.num_denied_calls,
            num_dry_run_calls=gateway.num_dry_run_calls,
        )

    def _detect_regressions(self, run_result: RunResult) -> list[RegressionEntry]:
        if self.baseline is None:
            return []
        report = RegressionComparator().compare([self.baseline], [run_result])
        return report.entries

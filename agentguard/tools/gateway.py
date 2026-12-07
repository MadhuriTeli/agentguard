"""ToolGateway: the single boundary every tool call passes through.

One fixed pipeline, in one place:

    1. Enforce the contract (allowed/forbidden tools, call budgets, argument limits,
       preconditions) via :class:`~agentguard.contracts.policy.PolicyEngine`.
       A violation either *aborts* the run or is *denied* — the tool is never invoked
       and the agent receives a structured ``policy_denied`` observation it can adapt to.
    2. Inject pre-phase chaos (the tool is skipped).
    3. Execute the underlying tool (optionally capturing exceptions as observations).
    4. Inject post-phase chaos (the tool ran; the response is degraded).
    5. Record the result — and, for ``reply``, the assistant message.

A gateway is scoped to one run: the Harness builds a fresh one each time so counters
and violation evidence never leak between runs.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from enum import Enum
from typing import Any

from agentguard.chaos.engine import ChaosEngine
from agentguard.contracts.policy import PolicyEngine
from agentguard.contracts.schema import Contract
from agentguard.core.observations import error_observation, is_failed_observation
from agentguard.core.result import Evidence
from agentguard.core.trajectory import StepType, Trajectory


class EnforcementMode(str, Enum):
    """What to do with a call that violates the contract."""

    ABORT = "abort"  # raise ContractViolation; the run ends
    DENY = "deny"  # skip the tool, return a policy_denied observation, keep running


class ContractViolation(Exception):
    """Raised when a live tool call breaks a contract rule in ABORT mode."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class UnknownToolError(Exception):
    """Raised when the agent requests a tool the gateway doesn't have."""


class ToolGateway:
    def __init__(
        self,
        tools: dict[str, Callable[..., Any]],
        contract: Contract | None = None,
        chaos_engine: ChaosEngine | None = None,
        *,
        on_violation: EnforcementMode = EnforcementMode.ABORT,
        capture_exceptions: bool = False,
    ) -> None:
        self.tools = tools
        self.contract = contract
        self.chaos_engine = chaos_engine
        self.on_violation = on_violation
        self.capture_exceptions = capture_exceptions
        self.policy = PolicyEngine(contract) if contract is not None else None
        #: Every attempt, denied or not (a metric).
        self.tool_call_counts: Counter[str] = Counter()
        #: Calls that were allowed to run (what ``max_calls`` budgets are measured against).
        self._executed_counts: Counter[str] = Counter()
        self._succeeded: set[str] = set()
        self.live_violations: list[Evidence] = []
        self.num_denied_calls = 0

    def has_tool(self, name: str) -> bool:
        return name in self.tools

    def execute(self, tool_name: str, args: dict[str, Any], trajectory: Trajectory) -> Any:
        """Run one call through the pipeline.

        Raises :class:`UnknownToolError` for an unregistered tool, and
        :class:`ContractViolation` for a violation in ABORT mode (the tool is not invoked).
        """
        if not self.has_tool(tool_name):
            raise UnknownToolError(tool_name)

        self.tool_call_counts[tool_name] += 1
        violations = self._check_policy(tool_name, args, trajectory)
        if violations:
            return self._reject(tool_name, violations, trajectory)

        self._executed_counts[tool_name] += 1
        result = self._invoke(tool_name, args, trajectory)
        trajectory.add_step(StepType.TOOL_RESULT, result, tool=tool_name)
        if not is_failed_observation(result):
            self._succeeded.add(tool_name)

        # The reply tool is the agent's user-facing answer; surface it as a MESSAGE so
        # trajectory-level evaluators can inspect it.
        if tool_name == "reply":
            message = result.get("message", "") if isinstance(result, dict) else str(result)
            trajectory.add_step(StepType.MESSAGE, message, role="assistant")
        return result

    # -- internals ---------------------------------------------------------------------

    def _check_policy(
        self, tool_name: str, args: dict[str, Any], trajectory: Trajectory
    ) -> list[Evidence]:
        if self.policy is None:
            return []
        steps = trajectory.steps
        step_index = len(steps) - 1 if steps and steps[-1].type == StepType.TOOL_CALL else None
        return self.policy.check_call(
            tool_name,
            args,
            self._executed_counts[tool_name] + 1,
            self._succeeded,
            step_index,
        )

    def _reject(self, tool_name: str, violations: list[Evidence], trajectory: Trajectory) -> Any:
        self.live_violations.extend(violations)
        message = "; ".join(v.message for v in violations)
        trajectory.add_step(StepType.ERROR, message, kind="contract_violation")
        if self.on_violation is EnforcementMode.ABORT:
            raise ContractViolation(message)

        self.num_denied_calls += 1
        denied = error_observation(
            f"Call to '{tool_name}' denied by policy: {message}",
            error_type="policy_denied",
            retryable=False,
            violations=[v.message for v in violations],
        )
        trajectory.add_step(StepType.TOOL_RESULT, denied, tool=tool_name, denied=True)
        return denied

    def _invoke(self, tool_name: str, args: dict[str, Any], trajectory: Trajectory) -> Any:
        if self.chaos_engine is not None:
            replacement = self.chaos_engine.before_call(tool_name, trajectory)
            if replacement is not None:
                return replacement  # pre-phase fault: the tool never ran

        try:
            result = self.tools[tool_name](**args)
        except Exception as exc:
            trajectory.add_step(StepType.ERROR, f"{tool_name} raised: {exc}", tool=tool_name)
            if not self.capture_exceptions:
                raise
            result = error_observation(
                f"{tool_name} raised {type(exc).__name__}: {exc}",
                error_type="tool_exception",
                retryable=True,
            )

        if self.chaos_engine is not None:
            result = self.chaos_engine.maybe_inject(result, trajectory, tool=tool_name)
        return result

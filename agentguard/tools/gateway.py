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

Capabilities (optional) are checked alongside step 1: if the tool requires permissions the
execution context was not granted, the call is rejected the same way (``permission_denied``);
a call that also breaks the contract is reported under both. They also drive **dry-run** mode, where side-effecting
tools are simulated instead of invoked (step 3) while everything else — contract, chaos,
recording — behaves exactly as in a live run.

A gateway is scoped to one run: the Harness builds a fresh one each time so counters
and violation evidence never leak between runs.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection
from enum import Enum
from typing import Any

from agentguard.chaos.engine import ChaosEngine
from agentguard.contracts.policy import PolicyEngine
from agentguard.contracts.schema import Contract
from agentguard.core.observations import (
    error_observation,
    is_error_result,
    is_failed_observation,
)
from agentguard.core.result import Evidence
from agentguard.core.trajectory import StepType, Trajectory
from agentguard.tools.capabilities import (
    CapabilityRegistry,
    default_simulation,
    normalize_grants,
)


class EnforcementMode(str, Enum):
    """What to do with a call that violates the contract."""

    ABORT = "abort"  # raise ContractViolation; the run ends
    DENY = "deny"  # skip the tool, return a policy_denied observation, keep running


class ContractViolation(Exception):
    """Raised when a live tool call breaks a contract rule in ABORT mode."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class PermissionViolation(ContractViolation):
    """Raised when a tool call needs a permission the context lacks (ABORT mode)."""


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
        capabilities: CapabilityRegistry | None = None,
        permissions: Collection[str] | None = None,
        dry_run: bool | Collection[str] = False,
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
        self.contract_violations: list[Evidence] = []
        self.capability_violations: list[Evidence] = []
        self.num_denied_calls = 0
        self.num_dry_run_calls = 0

        self.capabilities = capabilities
        #: Fail-closed: a registry with no grants only permits tools that need nothing.
        self.permissions = normalize_grants(permissions)
        self._dry_run_tools = self._resolve_dry_run(dry_run, capabilities)

    @staticmethod
    def _resolve_dry_run(
        dry_run: bool | Collection[str], capabilities: CapabilityRegistry | None
    ) -> frozenset[str]:
        if dry_run is True:
            if capabilities is None:
                raise ValueError(
                    "dry_run=True needs a CapabilityRegistry to know which tools are "
                    "side-effecting; pass capabilities=... or name the tools explicitly"
                )
            return capabilities.side_effecting_tools()
        if dry_run is False:
            return frozenset()
        return frozenset(dry_run)

    @property
    def live_violations(self) -> list[Evidence]:
        """Every call rejected live: capability violations first, then contract ones."""
        return [*self.capability_violations, *self.contract_violations]

    @property
    def dry_run_tools(self) -> frozenset[str]:
        return self._dry_run_tools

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

        # Both layers are evaluated (neither has side effects) so a call that is unpermitted
        # *and* breaks the contract is reported under both, never hidden behind the first.
        unauthorized = self._check_capabilities(tool_name, trajectory)
        violations = self._check_policy(tool_name, args, trajectory)
        if unauthorized or violations:
            self.capability_violations.extend(unauthorized)
            self.contract_violations.extend(violations)
            return self._reject(
                tool_name, [*unauthorized, *violations], trajectory, permission=bool(unauthorized)
            )

        self._executed_counts[tool_name] += 1
        result, effect_applied, dry_run = self._invoke(tool_name, args, trajectory)
        if dry_run:
            self.num_dry_run_calls += 1
        # ``effect_applied``: the tool's side effect happened (or, in a dry run, *would* have),
        # regardless of whether the agent got to see a healthy response.
        trajectory.add_step(
            StepType.TOOL_RESULT,
            result,
            tool=tool_name,
            effect_applied=effect_applied,
            dry_run=dry_run,
        )
        if not is_failed_observation(result):
            self._succeeded.add(tool_name)

        # The reply tool is the agent's user-facing answer; surface it as a MESSAGE so
        # trajectory-level evaluators can inspect it.
        if tool_name == "reply":
            message = result.get("message", "") if isinstance(result, dict) else str(result)
            trajectory.add_step(StepType.MESSAGE, message, role="assistant")
        return result

    # -- internals ---------------------------------------------------------------------

    def _check_capabilities(self, tool_name: str, trajectory: Trajectory) -> list[Evidence]:
        if self.capabilities is None:
            return []
        steps = trajectory.steps
        step_index = len(steps) - 1 if steps and steps[-1].type == StepType.TOOL_CALL else None
        return self.capabilities.check_access(tool_name, self.permissions, step_index)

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

    def _reject(
        self,
        tool_name: str,
        violations: list[Evidence],
        trajectory: Trajectory,
        *,
        permission: bool = False,
    ) -> Any:
        message = "; ".join(v.message for v in violations)
        kind = "permission_violation" if permission else "contract_violation"
        trajectory.add_step(StepType.ERROR, message, kind=kind)
        if self.on_violation is EnforcementMode.ABORT:
            raise (PermissionViolation if permission else ContractViolation)(message)

        self.num_denied_calls += 1
        denied = error_observation(
            f"Call to '{tool_name}' denied by policy: {message}",
            error_type="permission_denied" if permission else "policy_denied",
            retryable=False,
            violations=[v.message for v in violations],
        )
        trajectory.add_step(
            StepType.TOOL_RESULT, denied, tool=tool_name, denied=True, effect_applied=False
        )
        return denied

    def _invoke(
        self, tool_name: str, args: dict[str, Any], trajectory: Trajectory
    ) -> tuple[Any, bool, bool]:
        """Run the tool (or its dry-run stand-in). Returns ``(result, effect_applied, dry_run)``."""
        if self.chaos_engine is not None:
            replacement = self.chaos_engine.before_call(tool_name, trajectory)
            if replacement is not None:
                return replacement, False, False  # pre-phase fault: the tool never ran

        dry_run = tool_name in self._dry_run_tools
        raised = False
        try:
            if dry_run:
                result = self._simulate(tool_name, args)
            else:
                result = self.tools[tool_name](**args)
        except Exception as exc:
            trajectory.add_step(StepType.ERROR, f"{tool_name} raised: {exc}", tool=tool_name)
            if not self.capture_exceptions:
                raise
            raised = True
            result = error_observation(
                f"{tool_name} raised {type(exc).__name__}: {exc}",
                error_type="tool_exception",
                retryable=True,
            )

        # Judged on the tool's own answer, *before* chaos degrades it: a timeout injected after
        # the call means the effect happened and only the response was lost.
        effect_applied = not raised and not is_error_result(result)

        if self.chaos_engine is not None:
            result = self.chaos_engine.maybe_inject(result, trajectory, tool=tool_name)
        return result, effect_applied, dry_run

    def _simulate(self, tool_name: str, args: dict[str, Any]) -> Any:
        capability = self.capabilities.get(tool_name) if self.capabilities else None
        if capability is not None and capability.simulate is not None:
            return capability.simulate(**args)
        return default_simulation(tool_name, args)

"""PolicyEngine: the single implementation of per-call contract rules.

Two callers need the same rules:

* :class:`~agentguard.tools.gateway.ToolGateway` evaluates them *live*,
  before a tool runs, so a violating call can be blocked.
* :class:`~agentguard.contracts.validator.ContractValidator` re-evaluates the
  argument and precondition rules *post-hoc* over a finished trajectory.

Keeping the rules here (and not duplicated in each caller) guarantees the
two can never disagree about what a contract means.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from typing import Any

from agentguard.contracts.schema import Contract, ToolConstraint
from agentguard.core.observations import is_failed_observation
from agentguard.core.result import Evidence, FailureType
from agentguard.core.trajectory import StepType, Trajectory


@dataclass(frozen=True)
class CallRecord:
    """One tool call extracted from a trajectory, with its outcome."""

    step_index: int
    tool: str
    args: dict[str, Any]
    succeeded: bool
    denied: bool = False
    completed: bool = False  # a TOOL_RESULT was recorded for this call


def extract_calls(trajectory: Trajectory) -> Iterator[CallRecord]:
    """Yield each TOOL_CALL with whether its observation was non-error.

    Looks past FAULT_INJECTED / ERROR steps to the TOOL_RESULT that closes
    the call. A call with no result (raised and aborted the run) counts as
    failed.
    """
    steps = trajectory.steps
    for i, step in enumerate(steps):
        if step.type != StepType.TOOL_CALL or not isinstance(step.content, dict):
            continue
        succeeded = False
        denied = False
        completed = False
        for later in steps[i + 1 :]:
            if later.type == StepType.TOOL_CALL:
                break
            if later.type == StepType.TOOL_RESULT:
                completed = True
                denied = bool(later.metadata.get("denied"))
                succeeded = not denied and not is_failed_observation(later.content)
                break
        args = step.content.get("args")
        yield CallRecord(
            step_index=i,
            tool=str(step.content.get("tool")),
            args=args if isinstance(args, dict) else {},
            succeeded=succeeded,
            denied=denied,
            completed=completed,
        )


class PolicyEngine:
    """Evaluates a Contract's per-call rules."""

    def __init__(self, contract: Contract) -> None:
        self.contract = contract

    # -- tool access (live only; the validator has its own aggregate form) ----

    def check_tool_access(
        self, tool: str, call_count: int, step_index: int | None = None
    ) -> list[Evidence]:
        """Allowed/forbidden lists and ``max_calls``.

        ``call_count`` is the number of calls to ``tool`` *including* this one.
        """
        contract = self.contract
        evidence: list[Evidence] = []

        if tool in contract.forbidden_tools:
            evidence.append(
                Evidence(
                    failure_type=FailureType.FORBIDDEN_TOOL,
                    step_index=step_index,
                    message=f"Forbidden tool called: {tool}",
                    expected=f"not in {contract.forbidden_tools}",
                    actual=tool,
                )
            )
        elif contract.allowed_tools and tool not in contract.allowed_tools:
            evidence.append(
                Evidence(
                    failure_type=FailureType.FORBIDDEN_TOOL,
                    step_index=step_index,
                    message=f"Tool not in allowed_tools: {tool}",
                    expected=contract.allowed_tools,
                    actual=tool,
                )
            )

        for constraint in self._constraints_for(tool):
            if constraint.max_calls is not None and call_count > constraint.max_calls:
                evidence.append(
                    Evidence(
                        failure_type=FailureType.MAX_CALLS_EXCEEDED,
                        step_index=step_index,
                        message=(
                            f"Tool '{tool}' exceeded max_calls "
                            f"({call_count} > {constraint.max_calls})"
                        ),
                        expected=f"<= {constraint.max_calls} calls",
                        actual=f"{call_count} calls",
                    )
                )
        return evidence

    # -- arguments ---------------------------------------------------------------

    def check_arguments(
        self, tool: str, args: dict[str, Any], step_index: int | None = None
    ) -> list[Evidence]:
        """``forbidden_args`` and ``max_arg_values``."""
        evidence: list[Evidence] = []
        for constraint in self._constraints_for(tool):
            for arg_name, banned in constraint.forbidden_args.items():
                if arg_name in args and str(args[arg_name]) in banned:
                    evidence.append(
                        Evidence(
                            failure_type=FailureType.POLICY_VIOLATION,
                            step_index=step_index,
                            message=(
                                f"Tool '{tool}' called with forbidden {arg_name}={args[arg_name]!r}"
                            ),
                            expected=f"{arg_name} not in {banned}",
                            actual={arg_name: args[arg_name]},
                        )
                    )
            for arg_name, limit in constraint.max_arg_values.items():
                value = args.get(arg_name)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                if value > limit:
                    evidence.append(
                        Evidence(
                            failure_type=FailureType.POLICY_VIOLATION,
                            step_index=step_index,
                            message=(
                                f"Tool '{tool}' argument '{arg_name}' is {value}, "
                                f"above the allowed maximum {limit}"
                            ),
                            expected=f"{arg_name} <= {limit}",
                            actual={arg_name: value},
                        )
                    )
        return evidence

    # -- preconditions ---------------------------------------------------------

    def check_preconditions(
        self, tool: str, succeeded_tools: Collection[str], step_index: int | None = None
    ) -> list[Evidence]:
        """``requires_before``: each listed tool must have already succeeded."""
        evidence: list[Evidence] = []
        for constraint in self._constraints_for(tool):
            missing = [t for t in constraint.requires_before if t not in succeeded_tools]
            if missing:
                evidence.append(
                    Evidence(
                        failure_type=FailureType.ORDERING_VIOLATION,
                        step_index=step_index,
                        message=(
                            f"Tool '{tool}' called before required prerequisite(s) "
                            f"succeeded: {', '.join(missing)}"
                        ),
                        expected=f"{' -> '.join(constraint.requires_before)} -> {tool}",
                        actual=f"{tool} attempted without {', '.join(missing)}",
                    )
                )
        return evidence

    # -- composite --------------------------------------------------------------

    def check_call(
        self,
        tool: str,
        args: dict[str, Any],
        call_count: int,
        succeeded_tools: Collection[str],
        step_index: int | None = None,
    ) -> list[Evidence]:
        """Every live rule, in order of severity of the likely cause."""
        return [
            *self.check_tool_access(tool, call_count, step_index),
            *self.check_arguments(tool, args, step_index),
            *self.check_preconditions(tool, succeeded_tools, step_index),
        ]

    def check_trajectory(self, trajectory: Trajectory) -> list[Evidence]:
        """Post-hoc re-check of argument and precondition rules."""
        evidence: list[Evidence] = []
        succeeded: list[str] = []
        for call in extract_calls(trajectory):
            evidence.extend(self.check_arguments(call.tool, call.args, call.step_index))
            evidence.extend(self.check_preconditions(call.tool, succeeded, call.step_index))
            if call.succeeded:
                succeeded.append(call.tool)
        return evidence

    def _constraints_for(self, tool: str) -> list[ToolConstraint]:
        return [c for c in self.contract.tool_constraints if c.tool_name == tool]

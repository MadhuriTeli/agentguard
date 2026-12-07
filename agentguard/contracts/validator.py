"""Validates a finished Trajectory against a Contract."""

from __future__ import annotations

from agentguard.contracts.policy import PolicyEngine, extract_calls
from agentguard.contracts.schema import Contract
from agentguard.core.result import EvalResult, Evidence, FailureType, Verdict
from agentguard.core.trajectory import StepType, Trajectory


class ContractValidator:
    """Checks whether a trajectory complied with a contract.

    Per-call rules (allowed/forbidden tools, ``max_calls``, argument limits,
    ``requires_before``) are delegated to :class:`PolicyEngine` — the *same* code the
    live :class:`~agentguard.tools.gateway.ToolGateway` runs — so the post-hoc and live
    verdicts can never disagree. Aggregate rules (required tools/steps, ``max_turns``)
    live here because they are only knowable once the run is over.

    A call the gateway *denied* never executed, so it does not satisfy a required
    step or count against ``max_calls`` — but the attempt itself is still reported.
    """

    name = "contract_validator"

    def validate(self, trajectory: Trajectory, contract: Contract) -> EvalResult:
        policy = PolicyEngine(contract)
        evidence: list[Evidence] = []
        calls = list(extract_calls(trajectory))

        # Per-call rules, replayed in order with the same bookkeeping the gateway uses.
        executed: dict[str, int] = {}
        succeeded: list[str] = []
        for call in calls:
            count = executed.get(call.tool, 0) + 1
            evidence.extend(
                [
                    *policy.check_tool_access(call.tool, count, call.step_index),
                    *policy.check_arguments(call.tool, call.args, call.step_index),
                    *policy.check_preconditions(call.tool, succeeded, call.step_index),
                ]
            )
            if not call.denied:
                executed[call.tool] = count
            if call.succeeded:
                succeeded.append(call.tool)

        effective = [c.tool for c in calls if not c.denied]

        for constraint in contract.tool_constraints:
            if constraint.required and constraint.tool_name not in effective:
                evidence.append(
                    Evidence(
                        failure_type=FailureType.MISSING_REQUIRED_STEP,
                        message=f"Required tool never called: {constraint.tool_name}",
                        expected=f"{constraint.tool_name} called at least once",
                        actual="never called",
                    )
                )

        # Required steps: an ordered subsequence of effective calls.
        if contract.required_steps:
            cursor = 0
            for tool in effective:
                if (
                    cursor < len(contract.required_steps)
                    and tool == contract.required_steps[cursor]
                ):
                    cursor += 1
            if cursor < len(contract.required_steps):
                missing = contract.required_steps[cursor:]
                # Present-but-out-of-order is a different, actionable fact from never-called.
                failure_type = (
                    FailureType.ORDERING_VIOLATION
                    if missing[0] in effective
                    else FailureType.MISSING_REQUIRED_STEP
                )
                evidence.append(
                    Evidence(
                        failure_type=failure_type,
                        message="Required steps not completed in order: " + " -> ".join(missing),
                        expected=" -> ".join(contract.required_steps),
                        actual=" -> ".join(effective) or "(no tool calls)",
                    )
                )

        if contract.max_turns is not None:
            n_messages = sum(1 for s in trajectory.steps if s.type == StepType.MESSAGE)
            if n_messages > contract.max_turns:
                evidence.append(
                    Evidence(
                        failure_type=FailureType.MAX_TURNS_EXCEEDED,
                        message=f"Exceeded max_turns: {n_messages} > {contract.max_turns}",
                        expected=f"<= {contract.max_turns} turns",
                        actual=f"{n_messages} turns",
                    )
                )

        evidence = dedupe_evidence(evidence)
        return EvalResult(
            name=self.name,
            verdict=Verdict.FAIL if evidence else Verdict.PASS,
            reason="; ".join(e.message for e in evidence) if evidence else "Contract satisfied",
            details={"called_tools": [c.tool for c in calls]},
            evidence=evidence,
        )


def dedupe_evidence(evidence: list[Evidence]) -> list[Evidence]:
    """Drop repeats of the same finding (same type, step and message), keeping order."""
    seen: set[tuple[object, ...]] = set()
    unique: list[Evidence] = []
    for e in evidence:
        key = (e.failure_type, e.step_index, e.message)
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique

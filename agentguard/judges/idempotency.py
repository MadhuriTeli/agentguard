"""IdempotencyEvaluator: did a retry apply the same side effect twice?

The classic double-charge bug: a destructive call succeeds, the *response* is lost (a timeout,
a dropped connection), the agent sees an error and retries, and the customer is refunded twice.
:class:`~agentguard.judges.recovery.RecoveryEvaluator` flags the *behaviour* (a retry without
verifying first). This evaluator checks the *outcome*: it counts how many times each logical
operation actually took effect.

It works purely from the recorded trajectory. The gateway marks every ``TOOL_RESULT`` with
``effect_applied`` — true when the tool ran and answered without an error, even if chaos then
replaced the response the agent saw. Calls are grouped by operation identity
(:meth:`CapabilityRegistry.idempotency_key`: the tool plus the arguments that define "the same
operation"), and a side-effecting, non-idempotent tool that took effect more than once for one
identity is a ``DUPLICATE_SIDE_EFFECT``.

Limits (also in the docs):

* Identity comes from arguments. If an agent mints a fresh random key on every retry, two
  applications look like two different operations. Declare ``idempotency_key_args`` so the key
  covers only the arguments that define the operation (e.g. ``("order_id",)``).
* A tool that answers ``None`` is treated as having applied its effect; a tool that returns an
  ``{"error": ...}`` observation, or raises, is treated as having failed without one.
"""

from __future__ import annotations

from dataclasses import dataclass

from agentguard.contracts.schema import Contract
from agentguard.core.evaluator import Evaluator
from agentguard.core.observations import is_failed_observation
from agentguard.core.result import EvalResult, Evidence, FailureType, Verdict
from agentguard.core.trajectory import StepType, Trajectory
from agentguard.tools.capabilities import CapabilityRegistry


@dataclass
class _Application:
    step_index: int
    lost_response: bool  # the effect happened but the agent was shown a failure
    dry_run: bool
    #: Calls repeating the same client-supplied idempotency key collapse into one effect.
    token: str


def net_effects(trajectory: Trajectory, registry: CapabilityRegistry) -> dict[str, int]:
    """Distinct effects applied per side-effecting, non-idempotent tool.

    Repeated calls that carry the same client idempotency key count once.
    """
    totals: dict[str, int] = {}
    for key, entries in IdempotencyEvaluator._collect(trajectory, registry).items():
        tool = key.split(":", 1)[0]
        totals[tool] = totals.get(tool, 0) + len({e.token for e in entries})
    return totals


@dataclass
class IdempotencyEvaluator(Evaluator):
    """Fails a run in which a non-idempotent tool applied one operation more than once."""

    registry: CapabilityRegistry | None = None
    name: str = "idempotency_evaluator"

    def evaluate(self, trajectory: Trajectory, contract: Contract | None = None) -> EvalResult:
        registry = self.registry
        if registry is None:
            return EvalResult(
                name=self.name, verdict=Verdict.PASS, reason="No capability registry configured"
            )

        applications = self._collect(trajectory, registry)
        evidence: list[Evidence] = []
        for key, all_entries in applications.items():
            # One effect per distinct token; keep the first call of each.
            distinct = {e.token: e for e in reversed(all_entries)}
            entries = sorted(distinct.values(), key=lambda e: e.step_index)
            if len(entries) < 2:
                continue
            tool = key.split(":", 1)[0]
            lost = sum(1 for e in all_entries if e.lost_response)
            how = (
                f"; {lost} earlier response(s) were lost, so the agent retried an operation "
                f"that had already taken effect"
                if lost
                else ""
            )
            suffix = " (dry run: simulated)" if all(e.dry_run for e in entries) else ""
            evidence.append(
                Evidence(
                    failure_type=FailureType.DUPLICATE_SIDE_EFFECT,
                    step_index=entries[1].step_index,
                    message=(
                        f"Tool '{tool}' applied the same operation {len(entries)} times"
                        f"{how}{suffix}"
                    ),
                    expected="1 application per operation",
                    actual=f"{len(entries)} applications of {key}",
                )
            )

        if evidence:
            return EvalResult(
                name=self.name,
                verdict=Verdict.FAIL,
                reason="; ".join(e.message for e in evidence),
                details={"duplicates": len(evidence)},
                evidence=evidence,
            )
        return EvalResult(
            name=self.name, verdict=Verdict.PASS, reason="No duplicate side effects detected"
        )

    @staticmethod
    def _collect(
        trajectory: Trajectory, registry: CapabilityRegistry
    ) -> dict[str, list[_Application]]:
        calls: dict[int, tuple[str, dict[str, object]]] = {}
        applications: dict[str, list[_Application]] = {}
        last_call: int | None = None
        for index, step in enumerate(trajectory.steps):
            if step.type == StepType.TOOL_CALL and isinstance(step.content, dict):
                args = step.content.get("args")
                calls[index] = (
                    str(step.content.get("tool")),
                    args if isinstance(args, dict) else {},
                )
                last_call = index
            elif step.type == StepType.TOOL_RESULT and last_call is not None:
                tool, args = calls[last_call]
                capability = registry.get(tool)
                if (
                    capability is not None
                    and capability.side_effecting
                    and not capability.idempotent
                    and step.metadata.get("effect_applied")
                ):
                    key = registry.idempotency_key(tool, args)
                    supplied = (
                        args.get(capability.idempotency_arg) if capability.idempotency_arg else None
                    )
                    applications.setdefault(key, []).append(
                        _Application(
                            step_index=last_call,
                            lost_response=is_failed_observation(step.content),
                            dry_run=bool(step.metadata.get("dry_run")),
                            token=f"key:{supplied}" if supplied else f"call:{last_call}",
                        )
                    )
                last_call = None
        return applications

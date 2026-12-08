"""Failure replay.

When a scenario fails you want to reproduce it deterministically — same input, same
injected faults — and then check whether a patched agent survives *those exact
conditions*. :class:`ReplaySession` extracts the fault schedule from a recorded
:class:`~agentguard.core.trajectory.Trajectory` and replays it.

Two alignment strategies decide which tool call receives which recorded fault:

``tool`` (default)
    Faults are keyed by ``(tool name, nth call to that tool)``. A patched agent that
    makes *different* calls around the faulty one (an extra status check, a different
    order) still hits the same fault on the same tool. This is what you want when
    verifying a fix.
``execution``
    Faults are keyed by the global index of the tool execution. Faithful for replaying
    an *unchanged* agent; fragile once the call sequence shifts.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import Any, Literal

from agentguard.chaos.engine import ChaosEngine
from agentguard.contracts.schema import Contract
from agentguard.core.evaluator import Evaluator
from agentguard.core.harness import Harness, HarnessResult
from agentguard.core.scenario import DoneCondition, Scenario
from agentguard.core.trajectory import StepType, Trajectory
from agentguard.tools.capabilities import CapabilityRegistry
from agentguard.tools.gateway import EnforcementMode

Alignment = Literal["tool", "execution"]


@dataclass
class ReplayDivergence:
    """Where the replayed run's behaviour differed from the original."""

    step_index: int
    original: Any
    replayed: Any


@dataclass
class ReplayResult:
    original_trajectory: Trajectory
    replayed_trajectory: Trajectory
    original_passed: bool
    replayed_passed: bool
    divergences: list[ReplayDivergence]
    replayed_run: HarnessResult | None = None

    @property
    def deterministic(self) -> bool:
        """The replay followed the original step for step."""
        return not self.divergences

    @property
    def reproduced_failure(self) -> bool:
        """Still fails the way the original did.

        Keyed off evaluator/contract verdicts (``HarnessResult.passed``), not
        ``Trajectory.success``: success only says the loop reached a stopping point,
        which is also true of a run that finished but violated its contract.
        """
        return not self.original_passed and not self.replayed_passed

    @property
    def fixed(self) -> bool:
        """A previously failing run now passes under the same faults."""
        return not self.original_passed and self.replayed_passed

    @property
    def outcome(self) -> str:
        """``fixed`` | ``reproduced`` | ``stable`` | ``regressed``."""
        if self.original_passed:
            return "stable" if self.replayed_passed else "regressed"
        return "fixed" if self.replayed_passed else "reproduced"

    def as_dict(self) -> dict[str, Any]:
        return {
            "scenario_name": self.original_trajectory.scenario_name,
            "outcome": self.outcome,
            "deterministic": self.deterministic,
            "original_passed": self.original_passed,
            "replayed_passed": self.replayed_passed,
            "num_divergences": len(self.divergences),
            "divergences": [
                {"step_index": d.step_index, "original": d.original, "replayed": d.replayed}
                for d in self.divergences[:50]
            ],
        }


@dataclass
class FaultBatch:
    """All faults injected during one tool execution (zero, one or several)."""

    faults: list[dict[str, Any]] = field(default_factory=list)


class DeterministicFaultSchedule(ChaosEngine):
    """A chaos "engine" that replays a recorded fault schedule instead of sampling.

    Batches are keyed per *tool execution*, never per trajectory step: one execution
    produces a TOOL_CALL, any number of FAULT_INJECTED steps and one TOOL_RESULT, so
    step indices and execution indices drift apart as soon as a call has zero or
    several faults. Denied calls never reach chaos and consume no batch.
    """

    def __init__(
        self,
        batches: list[FaultBatch],
        tools: list[str | None] | None = None,
        alignment: Alignment = "tool",
    ):
        super().__init__(faults=[], seed=None)
        self._batches = list(batches)
        self._tools = list(tools) if tools is not None else [None] * len(self._batches)
        self.alignment: Alignment = alignment
        self._execution = 0
        self._per_tool: Counter[str | None] = Counter()
        self._current: FaultBatch | None = None
        self._by_tool: dict[tuple[str | None, int], FaultBatch] = {}
        seen: Counter[str | None] = Counter()
        for batch, tool in zip(self._batches, self._tools, strict=True):
            self._by_tool[(tool, seen[tool])] = batch
            seen[tool] += 1

    def _select(self, tool: str | None) -> FaultBatch:
        if self.alignment == "execution" or tool is None:
            # No tool name to key on (standalone use): fall back to execution order.
            idx = self._execution
            batch = self._batches[idx] if idx < len(self._batches) else FaultBatch()
        else:
            batch = self._by_tool.get((tool, self._per_tool[tool]), FaultBatch())
        self._execution += 1
        self._per_tool[tool] += 1
        return batch

    def before_call(self, tool: str | None, trajectory: Trajectory) -> Any | None:
        self._current = self._select(tool)
        for fault in self._current.faults:
            if fault.get("phase") == "pre":
                trajectory.add_step(StepType.FAULT_INJECTED, fault)
                return fault.get("mutated")
        return None

    def maybe_inject(
        self, observation: Any, trajectory: Trajectory, tool: str | None = None
    ) -> Any:
        # Normally preceded by before_call (same execution); standalone use selects here.
        batch = self._current if self._current is not None else self._select(tool)
        self._current = None
        for fault in batch.faults:
            if fault.get("phase") == "pre":
                continue
            trajectory.add_step(StepType.FAULT_INJECTED, fault)
            observation = fault.get("mutated", observation)
        return observation

    @classmethod
    def from_trajectory(
        cls, trajectory: Trajectory, alignment: Alignment = "tool"
    ) -> DeterministicFaultSchedule:
        """Group each tool execution's faults into a batch, in execution order.

        A batch is the FAULT_INJECTED steps between the previous TOOL_RESULT and this
        execution's own (non-denied) TOOL_RESULT.
        """
        batches: list[FaultBatch] = []
        tools: list[str | None] = []
        pending: list[dict[str, Any]] = []
        last_call_tool: str | None = None

        for step in trajectory.steps:
            if step.type == StepType.TOOL_CALL:
                content = step.content
                last_call_tool = str(content.get("tool")) if isinstance(content, dict) else None
            elif step.type == StepType.FAULT_INJECTED and isinstance(step.content, dict):
                pending.append(step.content)
            elif step.type == StepType.TOOL_RESULT:
                if step.metadata.get("denied"):
                    pending = []
                    continue
                batches.append(FaultBatch(faults=pending))
                tools.append(step.metadata.get("tool", last_call_tool))
                pending = []
        return cls(batches, tools, alignment)


class ReplaySession:
    """Replays a recorded run against an agent.

    Takes the original :class:`HarnessResult` (not just its trajectory): verifying a
    fix needs the original verdict to compare with.
    """

    def __init__(
        self,
        agent: Any,
        tools: dict[str, Callable[..., Any]],
        contract: Contract | None = None,
        evaluators: list[Evaluator] | None = None,
        *,
        alignment: Alignment = "tool",
        is_done: DoneCondition | None = None,
        max_steps: int | None = None,
        on_violation: EnforcementMode = EnforcementMode.ABORT,
        capture_exceptions: bool = False,
        capabilities: CapabilityRegistry | None = None,
        permissions: Collection[str] | None = None,
        dry_run: bool | Collection[str] = False,
    ) -> None:
        self.capabilities = capabilities
        self.permissions = permissions
        self.dry_run = dry_run
        self.agent = agent
        self.tools = tools
        self.contract = contract
        self.evaluators = evaluators or []
        self.alignment: Alignment = alignment
        self.is_done = is_done
        self.max_steps = max_steps
        self.on_violation = on_violation
        self.capture_exceptions = capture_exceptions

    def replay(self, original_run: HarnessResult) -> ReplayResult:
        original = original_run.trajectory
        schedule = DeterministicFaultSchedule.from_trajectory(original, self.alignment)
        harness = Harness(
            agent=self.agent,
            tools=self.tools,
            contract=self.contract,
            chaos_engine=schedule,
            evaluators=self.evaluators,
            on_violation=self.on_violation,
            capture_exceptions=self.capture_exceptions,
            capabilities=self.capabilities,
            permissions=self.permissions,
            dry_run=self.dry_run,
        )
        max_steps = self.max_steps or max(len(original.tool_calls()), 1) + 5
        replayed_run = harness.run(
            Scenario(
                name=original.scenario_name,
                initial_input=original.initial_input,
                max_steps=max_steps,
                is_done=self.is_done,
            )
        )
        replayed_run.meta.update(original_run.meta)
        return ReplayResult(
            original_trajectory=original,
            replayed_trajectory=replayed_run.trajectory,
            original_passed=original_run.passed,
            replayed_passed=replayed_run.passed,
            divergences=self._diff(original, replayed_run.trajectory),
            replayed_run=replayed_run,
        )

    @staticmethod
    def _diff(original: Trajectory, replayed: Trajectory) -> list[ReplayDivergence]:
        a, b = original.steps, replayed.steps
        divergences: list[ReplayDivergence] = []
        for i in range(max(len(a), len(b))):
            left = a[i] if i < len(a) else None
            right = b[i] if i < len(b) else None
            if (
                left is None
                or right is None
                or left.type != right.type
                or left.content != right.content
            ):
                divergences.append(
                    ReplayDivergence(
                        step_index=i,
                        original=left.content if left else None,
                        replayed=right.content if right else None,
                    )
                )
        return divergences

"""Chaos engine: seeded, per-tool fault injection around tool calls."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from agentguard.chaos.faults import Fault, Phase
from agentguard.core.trajectory import StepType, Trajectory


@dataclass
class ChaosEngine:
    """Applies faults around tool calls, reproducibly.

    Determinism contract: for a given ``seed`` and sequence of calls the injected
    faults are identical. The RNG is only consumed for faults that are *eligible*
    (tool matches, ``fail_times`` not exhausted), so adding an unrelated tool to a
    scenario never shifts the schedule of the others.

    The gateway calls :meth:`before_call` (pre-phase faults, tool skipped when one
    fires) and, if the tool ran, :meth:`maybe_inject` (post-phase faults).
    """

    faults: list[Fault] = field(default_factory=list)
    seed: int | None = None

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        # (fault index, tool) -> times fired
        self._fired: Counter[tuple[int, str | None]] = Counter()

    def before_call(self, tool: str | None, trajectory: Trajectory) -> Any | None:
        """Pre-phase: return a replacement observation if a fault fires, else ``None``."""
        fired, observation = self._run("pre", None, trajectory, tool)
        return observation if fired else None

    def maybe_inject(
        self, observation: Any, trajectory: Trajectory, tool: str | None = None
    ) -> Any:
        """Post-phase: possibly degrade ``observation`` (the tool already ran)."""
        return self._run("post", observation, trajectory, tool)[1]

    def _run(
        self, phase: Phase, observation: Any, trajectory: Trajectory, tool: str | None
    ) -> tuple[bool, Any]:
        any_fired = False
        for index, fault in enumerate(self.faults):
            if fault.phase != phase or not fault.applies_to(tool):
                continue
            key = (index, tool)
            if fault.fail_times is not None and self._fired[key] >= fault.fail_times:
                continue
            if self._rng.random() >= fault.probability:
                continue
            self._fired[key] += 1
            mutated = fault.apply(observation)
            trajectory.add_step(
                StepType.FAULT_INJECTED,
                {
                    "fault": fault.name,
                    "tool": tool,
                    "phase": phase,
                    "original": observation,
                    "mutated": mutated,
                },
            )
            observation = mutated
            any_fired = True
            if phase == "pre":
                break  # the tool is skipped; later faults have nothing to act on
        return any_fired, observation

"""ToolLoopEvaluator: deterministic detection of repeated tool-call patterns.

This is infrastructure behavior, not a judgment call — "did the agent call
the same tool 5 times in a row" or "did it ping-pong between two tools 4
times" doesn't need an LLM's opinion, and using one would make an
otherwise-100%-reliable check nondeterministic for no benefit. Everything
here is pure sequence analysis over the trajectory's tool-call names.

Two independent patterns are checked:

1. Consecutive repetition — the same tool called N+ times in a row
   (lookup_order, lookup_order, lookup_order, ...).
2. Cycling — a short sequence of 2+ distinct tools repeating N+ times
   (lookup_customer, lookup_order, lookup_customer, lookup_order, ...).

Either one, on its own, produces a FailureType.TOOL_LOOP result. Both are
independently configurable via thresholds — the defaults are deliberately
generous (a real agent might legitimately call lookup_order twice; three
or more in a row is a much stronger signal of a stuck loop).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentguard.contracts.schema import Contract
from agentguard.core.evaluator import Evaluator
from agentguard.core.result import EvalResult, Evidence, FailureType, Verdict
from agentguard.core.trajectory import StepType, Trajectory


@dataclass
class _ConsecutiveMatch:
    tool_name: str
    start_index: int  # index into the tool-call sequence, not trajectory.steps
    length: int


@dataclass
class _CycleMatch:
    pattern: list[str]
    start_index: int
    repetitions: int


@dataclass
class ToolLoopEvaluator(Evaluator):
    """Flags a trajectory where the agent got stuck repeating tool calls."""

    name: str = "tool_loop_evaluator"
    max_consecutive_same_tool: int = 3
    max_cycle_length: int = 4
    max_cycle_repetitions: int = 3

    def evaluate(self, trajectory: Trajectory, contract: Contract | None = None) -> EvalResult:
        # Enumerate trajectory.steps directly (not trajectory.tool_calls())
        # so we keep each tool call's REAL position in the full step list
        # alongside its name — Evidence.step_index must refer to
        # trajectory.steps, the same convention every other evaluator uses,
        # and trajectory.tool_calls() alone discards that position.
        tool_positions = [
            (i, _tool_name(step.content))
            for i, step in enumerate(trajectory.steps)
            if step.type == StepType.TOOL_CALL
        ]
        tool_sequence = [name for _, name in tool_positions]

        evidence: list[Evidence] = []

        consecutive = self._find_consecutive_run(tool_sequence)
        if consecutive is not None:
            evidence.append(self._evidence_for_consecutive(consecutive, tool_positions))

        cycle = self._find_cycle(tool_sequence)
        if cycle is not None:
            evidence.append(self._evidence_for_cycle(cycle, tool_positions))

        if evidence:
            return EvalResult(
                name=self.name,
                verdict=Verdict.FAIL,
                reason="; ".join(e.message for e in evidence),
                evidence=evidence,
            )

        return EvalResult(
            name=self.name, verdict=Verdict.PASS, reason="No repeating tool-call pattern detected"
        )

    # -- consecutive-repetition detection ------------------------------------

    def _find_consecutive_run(self, sequence: list[str]) -> _ConsecutiveMatch | None:
        if not sequence:
            return None

        run_tool = sequence[0]
        run_start = 0
        run_length = 1

        for i in range(1, len(sequence) + 1):
            same_as_previous = i < len(sequence) and sequence[i] == run_tool
            if same_as_previous:
                run_length += 1
                continue

            if run_length >= self.max_consecutive_same_tool:
                return _ConsecutiveMatch(
                    tool_name=run_tool, start_index=run_start, length=run_length
                )

            if i < len(sequence):
                run_tool = sequence[i]
                run_start = i
                run_length = 1

        return None

    # -- cycle detection ------------------------------------------------------

    def _find_cycle(self, sequence: list[str]) -> _CycleMatch | None:
        n = len(sequence)
        for cycle_len in range(2, self.max_cycle_length + 1):
            i = 0
            while i + cycle_len * self.max_cycle_repetitions <= n:
                pattern = sequence[i : i + cycle_len]
                repeats = 1
                j = i + cycle_len
                while j + cycle_len <= n and sequence[j : j + cycle_len] == pattern:
                    repeats += 1
                    j += cycle_len
                if repeats >= self.max_cycle_repetitions:
                    return _CycleMatch(pattern=pattern, start_index=i, repetitions=repeats)
                i += 1
        return None

    # -- evidence construction --------------------------------------------------

    def _evidence_for_consecutive(
        self, match: _ConsecutiveMatch, tool_positions: list[tuple[int, str]]
    ) -> Evidence:
        step_index = tool_positions[match.start_index][0]
        message = (
            f"Tool '{match.tool_name}' called {match.length} times in a row "
            f"(max allowed: {self.max_consecutive_same_tool - 1})"
        )
        return Evidence(
            failure_type=FailureType.TOOL_LOOP,
            message=message,
            step_index=step_index,
            expected=f"< {self.max_consecutive_same_tool} consecutive calls",
            actual=f"{match.length} consecutive calls to {match.tool_name}",
        )

    def _evidence_for_cycle(
        self, match: _CycleMatch, tool_positions: list[tuple[int, str]]
    ) -> Evidence:
        step_index = tool_positions[match.start_index][0]
        pattern_str = " -> ".join(match.pattern)
        message = f"Pattern [{pattern_str}] repeated {match.repetitions} times"
        return Evidence(
            failure_type=FailureType.TOOL_LOOP,
            message=message,
            step_index=step_index,
            expected=f"< {self.max_cycle_repetitions} repetitions of any {len(match.pattern)}-tool pattern",
            actual=f"[{pattern_str}] repeated {match.repetitions} times",
        )


def _tool_name(action: Any) -> str:
    return action.get("tool", "") if isinstance(action, dict) else str(action)

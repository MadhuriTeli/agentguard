"""Scenario: a single test case an agent is run through."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentguard.core.trajectory import Trajectory

DoneCondition = Callable[[Trajectory], bool]


def stop_after_tool(*tool_names: str) -> DoneCondition:
    """Build an ``is_done`` condition: stop once the latest tool call is one of ``tool_names``.

    Defaults to the ``reply`` convention used throughout AgentGuard, where the
    agent's user-facing answer is delivered through a ``reply`` tool.
    """
    names = frozenset(tool_names or ("reply",))

    def _is_done(trajectory: Trajectory) -> bool:
        calls = trajectory.tool_calls()
        if not calls:
            return False
        last = calls[-1].content
        return isinstance(last, dict) and last.get("tool") in names

    return _is_done


@dataclass
class Scenario:
    """Describes a single test case to run an agent through.

    ``is_done`` decides when a run has *completed*. When omitted the harness uses
    :func:`stop_after_tool` with the ``reply`` convention, so an agent that answers the
    user ends the run; a run that exhausts ``max_steps`` without finishing is a failure.
    """

    name: str
    initial_input: Any
    max_steps: int = 20
    is_done: DoneCondition | None = None

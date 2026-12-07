"""Data structures for capturing an agent's run as a trajectory.

A trajectory is the full, ordered record of what an agent did during a
single scenario run: the messages it exchanged, the tools it called, the
observations it received, and any errors or faults encountered along the way.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agentguard.core.serde import to_jsonable


class StepType(str, Enum):
    MESSAGE = "message"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    ERROR = "error"
    FAULT_INJECTED = "fault_injected"


@dataclass
class Step:
    """A single event within a trajectory."""

    type: StepType
    content: Any
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "content": to_jsonable(self.content),
            "timestamp": self.timestamp,
            "metadata": to_jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Step:
        return cls(
            type=StepType(data["type"]),
            content=data.get("content"),
            timestamp=float(data.get("timestamp", 0.0)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class Trajectory:
    """The complete recorded run of an agent against one scenario."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    agent_name: str = ""
    scenario_name: str = ""
    initial_input: Any = None
    steps: list[Step] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    success: bool | None = None
    # Why the run stopped: done | max_steps | contract_violation | unknown_tool |
    # agent_exception | tool_exception. ``None`` while the run is in flight.
    end_reason: str | None = None

    def add_step(self, step_type: StepType, content: Any, **metadata: Any) -> Step:
        step = Step(type=step_type, content=content, metadata=metadata)
        self.steps.append(step)
        return step

    def finish(self, success: bool, end_reason: str | None = None) -> None:
        self.ended_at = time.time()
        self.success = success
        self.end_reason = end_reason

    @property
    def duration_seconds(self) -> float | None:
        if self.ended_at is None:
            return None
        return self.ended_at - self.started_at

    def tool_calls(self) -> list[Step]:
        return [s for s in self.steps if s.type == StepType.TOOL_CALL]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "agent_name": self.agent_name,
            "scenario_name": self.scenario_name,
            "initial_input": to_jsonable(self.initial_input),
            "steps": [s.to_dict() for s in self.steps],
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "success": self.success,
            "end_reason": self.end_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trajectory:
        return cls(
            id=data["id"],
            agent_name=data.get("agent_name", ""),
            scenario_name=data.get("scenario_name", ""),
            initial_input=data.get("initial_input"),
            steps=[Step.from_dict(s) for s in data.get("steps", [])],
            started_at=float(data.get("started_at", 0.0)),
            ended_at=data.get("ended_at"),
            success=data.get("success"),
            end_reason=data.get("end_reason"),
        )

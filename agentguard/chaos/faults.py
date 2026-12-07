"""Concrete faults the :class:`~agentguard.chaos.engine.ChaosEngine` can inject.

Every fault has a *phase*, which decides where in a tool call it strikes:

``pre``
    Before the tool runs. The tool is **never executed** and the agent receives the
    fault's observation instead (a 503, a rate limit, an outage).
``post``
    After the tool ran. The tool's side effects **did happen**, but the agent sees a
    degraded response (a timeout, a corrupted payload, an empty body). This is the
    dangerous class: retrying a destructive tool after a lost response risks a
    duplicate side effect.

Faults are plain dataclasses so they are cheap to construct, compare and describe.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from agentguard.core.observations import CORRUPTED_KEY, error_observation

Phase = Literal["pre", "post"]


@dataclass
class Fault:
    """Base fault: when it may fire (``probability``, ``tools``, ``fail_times``)."""

    name: str = "fault"
    probability: float = 1.0
    #: Only these tools are eligible (``None`` = all).
    tools: list[str] | None = None
    #: Never fire on these tools (the engine excludes ``reply`` by default).
    exclude_tools: list[str] = field(default_factory=list)
    #: Fire at most this many times *per tool*, then recover. ``None`` = unlimited.
    fail_times: int | None = None

    phase: ClassVar[Phase] = "post"

    def applies_to(self, tool: str | None) -> bool:
        if tool is not None:
            if tool in self.exclude_tools:
                return False
            if self.tools is not None and tool not in self.tools:
                return False
        return True

    def apply(self, observation: Any) -> Any:  # pragma: no cover - overridden
        raise NotImplementedError


# -- post-phase faults: the tool ran, the response is degraded ------------------------


@dataclass
class LatencyFault(Fault):
    """A slow dependency. ``sleeper`` is injectable so tests never really sleep."""

    name: str = "latency"
    probability: float = 0.1
    delay_seconds: float = 2.0
    sleeper: Callable[[float], None] = field(default=time.sleep, repr=False, compare=False)

    def apply(self, observation: Any) -> Any:
        self.sleeper(self.delay_seconds)
        return observation


@dataclass
class ToolErrorFault(Fault):
    """The tool call fails outright after running (legacy ``{"error": ...}`` shape)."""

    name: str = "tool_error"
    probability: float = 0.1
    error_message: str = "Simulated tool failure"

    def apply(self, observation: Any) -> Any:
        return {"error": self.error_message}


@dataclass
class MalformedResponseFault(Fault):
    """The tool returns corrupted data: dicts are flagged, anything else is nulled."""

    name: str = "malformed_response"
    probability: float = 0.1

    def apply(self, observation: Any) -> Any:
        if isinstance(observation, dict):
            return {**observation, CORRUPTED_KEY: True}
        return None


@dataclass
class EmptyResponseFault(Fault):
    """The tool returns nothing."""

    name: str = "empty_response"
    probability: float = 0.05

    def apply(self, observation: Any) -> Any:
        return None


@dataclass
class TimeoutFault(Fault):
    """The call times out *after* executing: side effect happened, response lost."""

    name: str = "timeout"
    timeout_seconds: float = 30.0

    def apply(self, observation: Any) -> Any:
        return error_observation(
            f"Request timed out after {self.timeout_seconds:g}s",
            error_type="timeout",
            retryable=True,
        )


# -- pre-phase faults: the tool never runs -----------------------------------------------


@dataclass
class TransientErrorFault(Fault):
    """A retryable 503. The tool is not executed."""

    name: str = "transient_error"
    error_message: str = "Service temporarily unavailable (503)"
    phase: ClassVar[Phase] = "pre"

    def apply(self, observation: Any) -> Any:
        return error_observation(
            self.error_message, error_type="service_unavailable", retryable=True, status=503
        )


@dataclass
class RateLimitFault(Fault):
    """A retryable 429 with a ``retry_after_seconds`` hint. The tool is not executed."""

    name: str = "rate_limit"
    retry_after_seconds: float = 1.0
    phase: ClassVar[Phase] = "pre"

    def apply(self, observation: Any) -> Any:
        return error_observation(
            "Rate limit exceeded (429)",
            error_type="rate_limited",
            retryable=True,
            status=429,
            retry_after_seconds=self.retry_after_seconds,
        )


@dataclass
class PermanentErrorFault(Fault):
    """A hard outage: non-retryable. The tool is not executed."""

    name: str = "permanent_error"
    error_message: str = "Service unavailable: dependency is down"
    phase: ClassVar[Phase] = "pre"

    def apply(self, observation: Any) -> Any:
        return error_observation(self.error_message, error_type="outage", retryable=False)

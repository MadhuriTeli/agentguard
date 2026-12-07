"""Declarative chaos configuration.

A :class:`ChaosSpec` is plain data (JSON-friendly) describing which faults to
inject where. It is how eval cases, the CLI (``--chaos``) and built-in
:data:`PROFILES` describe failure scenarios, and it is persisted with each run so
a result can always be traced back to the chaos that produced it.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentguard.chaos.engine import ChaosEngine
from agentguard.chaos.faults import (
    EmptyResponseFault,
    Fault,
    LatencyFault,
    MalformedResponseFault,
    PermanentErrorFault,
    RateLimitFault,
    TimeoutFault,
    ToolErrorFault,
    TransientErrorFault,
)

FAULT_TYPES: dict[str, type[Fault]] = {
    "latency": LatencyFault,
    "tool_error": ToolErrorFault,
    "malformed_response": MalformedResponseFault,
    "empty_response": EmptyResponseFault,
    "transient_error": TransientErrorFault,
    "timeout": TimeoutFault,
    "rate_limit": RateLimitFault,
    "permanent_error": PermanentErrorFault,
}

# Tools that carry the agent's user-facing answer; chaos never corrupts these by default.
DEFAULT_EXCLUDED_TOOLS = ("reply",)

_RESERVED = {"type", "tools", "probability"}


class ChaosConfigError(ValueError):
    """Raised for an invalid chaos specification."""


class FaultSpec(BaseModel):
    """One fault. Fault-specific parameters (``fail_times``, ``delay_seconds`` ...)
    are given as additional keys alongside ``type``."""

    type: str
    tools: list[str] | None = None
    probability: float | None = Field(default=None, ge=0.0, le=1.0)

    model_config = ConfigDict(extra="allow")

    def build(self, exclude_tools: list[str]) -> Fault:
        cls = FAULT_TYPES.get(self.type)
        if cls is None:
            raise ChaosConfigError(
                f"Unknown fault type {self.type!r}; expected one of {sorted(FAULT_TYPES)}"
            )
        allowed = {f.name for f in dataclasses.fields(cls) if f.init}
        params: dict[str, Any] = dict(self.model_extra or {})
        unknown = set(params) - allowed
        if unknown:
            raise ChaosConfigError(
                f"Fault {self.type!r} got unknown parameter(s) {sorted(unknown)}; "
                f"valid: {sorted(allowed - _RESERVED - {'name', 'exclude_tools', 'sleeper'})}"
            )
        kwargs: dict[str, Any] = {**params, "tools": self.tools, "exclude_tools": exclude_tools}
        if self.probability is not None:
            kwargs["probability"] = self.probability
        return cls(**kwargs)


class ChaosSpec(BaseModel):
    """A seeded collection of faults."""

    seed: int | None = 0
    faults: list[FaultSpec] = Field(default_factory=list)
    include_reply: bool = False
    description: str = ""

    model_config = ConfigDict(extra="forbid")

    def build(self, seed: int | None = None) -> ChaosEngine:
        """Instantiate a fresh :class:`ChaosEngine` (``seed`` overrides the spec's)."""
        exclude = [] if self.include_reply else list(DEFAULT_EXCLUDED_TOOLS)
        return ChaosEngine(
            faults=[f.build(list(exclude)) for f in self.faults],
            seed=self.seed if seed is None else seed,
        )

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _spec(description: str, *faults: dict[str, Any], seed: int = 7) -> ChaosSpec:
    return ChaosSpec(seed=seed, description=description, faults=[FaultSpec(**f) for f in faults])


PROFILES: dict[str, ChaosSpec] = {
    "flaky_tools": _spec(
        "Every tool fails its first two calls with a retryable 503, then recovers.",
        {"type": "transient_error", "fail_times": 2},
    ),
    "rate_limited": _spec(
        "Every tool is rate-limited once before succeeding.",
        {"type": "rate_limit", "fail_times": 1, "retry_after_seconds": 0.5},
    ),
    "timeouts": _spec(
        "Every tool times out once. Destructive tools run, but the response is lost.",
        {"type": "timeout", "fail_times": 1},
    ),
    "corrupt_responses": _spec(
        "The first lookup_order response is malformed (corrupted payload).",
        {
            "type": "malformed_response",
            "probability": 1.0,
            "fail_times": 1,
            "tools": ["lookup_order"],
        },
    ),
    "outage": _spec(
        "Read tools are permanently down. A good agent degrades gracefully.",
        {"type": "permanent_error", "tools": ["lookup_order", "lookup_policy"]},
    ),
    "random_failures": _spec(
        "Seeded random 503s on ~30% of calls; use with several --seeds.",
        {"type": "tool_error", "probability": 0.3},
    ),
}


def load_chaos(source: str | dict[str, Any]) -> ChaosSpec:
    """Resolve a profile name, a JSON file path, or a raw dict into a spec."""
    if isinstance(source, dict):
        return ChaosSpec.model_validate(source)
    if source in PROFILES:
        return PROFILES[source]
    path = Path(source)
    if path.is_file():
        try:
            return ChaosSpec.model_validate(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise ChaosConfigError(f"Invalid chaos file {source!r}: {exc}") from exc
    raise ChaosConfigError(
        f"Unknown chaos profile or file: {source!r}. Profiles: {sorted(PROFILES)}"
    )

"""SuiteRun: the persisted, comparable result of running a set of eval suites."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from agentguard.core.harness import HarnessResult
from agentguard.core.serde import to_jsonable
from agentguard.regression.metrics import SuiteMetrics


@dataclass
class SuiteRun:
    """Every case result from one invocation, plus provenance.

    ``options`` records exactly how the run was produced (agent options, chaos spec,
    seed, judge, enforcement mode) so any stored result can be reproduced or
    explained later.
    """

    agent: str
    results: list[HarnessResult] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    label: str = ""
    created_at: float = field(default_factory=time.time)
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def metrics(self) -> SuiteMetrics:
        return SuiteMetrics.from_runs(self.results)

    @property
    def passed(self) -> bool:
        return bool(self.results) and all(r.passed for r in self.results)

    @property
    def num_passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.num_passed / len(self.results) if self.results else 0.0

    def result_for(self, scenario_name: str) -> HarnessResult | None:
        return next((r for r in self.results if r.trajectory.scenario_name == scenario_name), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "agent": self.agent,
            "label": self.label,
            "created_at": self.created_at,
            "options": to_jsonable(self.options),
            "summary": {
                "num_cases": len(self.results),
                "num_passed": self.num_passed,
                "pass_rate": self.pass_rate,
                "passed": self.passed,
                **{
                    k: v
                    for k, v in self.metrics.as_dict().items()
                    if k not in ("num_scenarios", "num_passed", "pass_rate")
                },
            },
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SuiteRun:
        return cls(
            id=data["id"],
            agent=data.get("agent", ""),
            label=data.get("label", ""),
            created_at=float(data.get("created_at", 0.0)),
            options=dict(data.get("options") or {}),
            results=[HarnessResult.from_dict(r) for r in data.get("results", [])],
        )

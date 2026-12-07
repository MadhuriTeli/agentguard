"""Storage interface. Depend on this protocol, not on SQLite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from agentguard.core.harness import HarnessResult
from agentguard.evaluation.suite_run import SuiteRun


class NotFoundError(LookupError):
    """Raised when a requested run, suite run or baseline does not exist."""


@dataclass(frozen=True)
class SuiteRunSummary:
    """A lightweight row for listings (no trajectories loaded)."""

    id: str
    agent: str
    label: str
    created_at: float
    num_cases: int
    num_passed: int
    options: dict[str, Any]

    @property
    def passed(self) -> bool:
        return self.num_cases > 0 and self.num_passed == self.num_cases

    @property
    def pass_rate(self) -> float:
        return self.num_passed / self.num_cases if self.num_cases else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "agent": self.agent,
            "label": self.label,
            "created_at": self.created_at,
            "num_cases": self.num_cases,
            "num_passed": self.num_passed,
            "pass_rate": self.pass_rate,
            "passed": self.passed,
            "options": self.options,
        }


@dataclass(frozen=True)
class StoredRun:
    """One case result as stored, with its parent suite run id."""

    suite_run_id: str
    result: HarnessResult


class RunRepository(Protocol):
    def save_suite_run(self, run: SuiteRun) -> None: ...

    def get_suite_run(self, ref: str) -> SuiteRun:
        """Fetch by id, id prefix, or ``latest``. Raises :class:`NotFoundError`."""
        ...

    def list_suite_runs(
        self, limit: int = 50, agent: str | None = None
    ) -> list[SuiteRunSummary]: ...

    def get_run(self, run_id: str) -> StoredRun: ...

    def set_baseline(self, name: str, suite_run_id: str, note: str = "") -> None: ...

    def get_baseline(self, name: str) -> SuiteRun: ...

    def list_baselines(self) -> list[dict[str, Any]]: ...

    def save_replay(self, run_id: str, payload: dict[str, Any]) -> str: ...

    def list_replays(self, run_id: str | None = None) -> list[dict[str, Any]]: ...

    def prune(self, keep: int) -> int:
        """Delete all but the newest ``keep`` suite runs (never baselines). Returns count."""
        ...

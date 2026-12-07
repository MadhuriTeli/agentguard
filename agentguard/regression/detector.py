"""Suite-level regression detection: baseline SuiteRun vs candidate SuiteRun.

Combines three complementary signals, because each alone misses real regressions:

1. **Verdict flips** — an evaluator/contract/execution check that passed on the
   baseline and fails on the candidate for the same scenario
   (:class:`~agentguard.regression.comparator.RegressionComparator`).
2. **New failure types** — a scenario that already failed before but now fails
   in a *new way* (e.g. a quality failure that became a safety failure). A flat
   pass→fail diff would call that "unchanged".
3. **Aggregate metrics** — pass rate, tool calls per scenario (retry storms),
   latency and contract/safety failure counts
   (:class:`~agentguard.regression.metrics.MetricsComparator`).

Scenarios present on only one side are reported (a deleted scenario can hide a
regression) but do not by themselves count as regressions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentguard.core.failure_report import SEVERITY_BY_CATEGORY
from agentguard.core.harness import HarnessResult
from agentguard.core.result import FailureType, RunResult, category_of
from agentguard.evaluation.suite_run import SuiteRun
from agentguard.regression.comparator import RegressionComparator, RegressionEntry
from agentguard.regression.metrics import MetricRegression, MetricsComparator


@dataclass(frozen=True)
class NewFailure:
    scenario_name: str
    failure_type: FailureType

    @property
    def category(self) -> str:
        return category_of(self.failure_type).value

    @property
    def severity(self) -> str:
        return SEVERITY_BY_CATEGORY[category_of(self.failure_type)]

    def as_dict(self) -> dict[str, str]:
        return {
            "scenario_name": self.scenario_name,
            "failure_type": self.failure_type.value,
            "category": self.category,
            "severity": self.severity,
        }


@dataclass
class RegressionAnalysis:
    baseline_id: str
    candidate_id: str
    entries: list[RegressionEntry] = field(default_factory=list)
    new_failures: list[NewFailure] = field(default_factory=list)
    metric_regressions: list[MetricRegression] = field(default_factory=list)
    metric_rows: list[dict[str, Any]] = field(default_factory=list)
    added_scenarios: list[str] = field(default_factory=list)
    removed_scenarios: list[str] = field(default_factory=list)

    @property
    def regressions(self) -> list[RegressionEntry]:
        return [e for e in self.entries if e.is_regression]

    @property
    def improvements(self) -> list[RegressionEntry]:
        return [e for e in self.entries if e.is_improvement]

    @property
    def regressed_scenarios(self) -> list[str]:
        """Scenarios with at least one verdict flip, in stable order."""
        return sorted({e.scenario_name for e in self.regressions})

    @property
    def num_regressions(self) -> int:
        """What the quality gate counts: verdict flips + regressed aggregate metrics."""
        return len(self.regressions) + len(self.metric_regressions)

    @property
    def has_regressions(self) -> bool:
        return self.num_regressions > 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "baseline_id": self.baseline_id,
            "candidate_id": self.candidate_id,
            "has_regressions": self.has_regressions,
            "num_regressions": self.num_regressions,
            "regressed_scenarios": self.regressed_scenarios,
            "regressions": [e.as_dict() for e in self.regressions],
            "improvements": [e.as_dict() for e in self.improvements],
            "new_failures": [f.as_dict() for f in self.new_failures],
            "metrics": self.metric_rows,
            "added_scenarios": self.added_scenarios,
            "removed_scenarios": self.removed_scenarios,
        }


def _as_run_result(result: HarnessResult) -> RunResult:
    return RunResult(
        trajectory_id=result.trajectory.id,
        agent_name=result.trajectory.agent_name,
        scenario_name=result.trajectory.scenario_name,
        eval_results=result.all_results,
    )


def _failure_types(result: HarnessResult) -> set[FailureType]:
    return {ft for r in result.all_results for ft in r.failure_types}


class RegressionDetector:
    def __init__(self, metrics: MetricsComparator | None = None) -> None:
        self.metrics = metrics or MetricsComparator()

    def analyze(self, baseline: SuiteRun, candidate: SuiteRun) -> RegressionAnalysis:
        base_by = {r.trajectory.scenario_name: r for r in baseline.results}
        cand_by = {r.trajectory.scenario_name: r for r in candidate.results}

        entries = (
            RegressionComparator()
            .compare(
                [_as_run_result(r) for r in baseline.results],
                [_as_run_result(r) for r in candidate.results],
            )
            .entries
        )

        new_failures = [
            NewFailure(name, ft)
            for name in sorted(set(base_by) & set(cand_by))
            for ft in sorted(
                _failure_types(cand_by[name]) - _failure_types(base_by[name]),
                key=lambda f: f.value,
            )
        ]

        metric_report = self.metrics.compare(baseline.results, candidate.results)
        return RegressionAnalysis(
            baseline_id=baseline.id,
            candidate_id=candidate.id,
            entries=entries,
            new_failures=new_failures,
            metric_regressions=metric_report.regressions,
            metric_rows=metric_report.summary_table(),
            added_scenarios=sorted(set(cand_by) - set(base_by)),
            removed_scenarios=sorted(set(base_by) - set(cand_by)),
        )

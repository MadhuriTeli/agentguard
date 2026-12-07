"""The report model: one JSON-friendly dict that every renderer (and the API) consumes."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

from agentguard.core.failure_report import SEVERITY_BY_CATEGORY
from agentguard.core.harness import HarnessResult
from agentguard.core.result import FailureCategory
from agentguard.core.serde import to_jsonable
from agentguard.evaluation.suite_run import SuiteRun
from agentguard.regression.detector import RegressionAnalysis, RegressionDetector
from agentguard.regression.gate import QualityGateResult

_SEVERITY_RANK = {"critical": 3, "high": 2, "medium": 1, "low": 0}


def case_row(result: HarnessResult) -> dict[str, Any]:
    """One summary row for a case result (used by reports and the API)."""
    report = result.failure_report()
    severities = [f.severity for f in report.failures]
    meta = result.meta
    return {
        "run_id": result.trajectory.id,
        "case_id": meta.get("case_id") or result.trajectory.scenario_name,
        "suite": meta.get("suite", ""),
        "verdict": result.verdict,
        "passed": result.passed,
        "tags": list(meta.get("tags") or []),
        "input": meta.get("input") or to_jsonable(result.trajectory.initial_input),
        "expected_behavior": meta.get("expected_behavior", ""),
        "tool_calls": result.metrics.num_tool_calls,
        "faults_injected": result.metrics.num_faults_injected,
        "denied_calls": result.metrics.num_denied_calls,
        "duration_ms": round((result.metrics.duration_seconds or 0.0) * 1000, 3),
        "failure_types": sorted({f.type.value for f in report.failures}),
        "categories": sorted({f.category.value for f in report.failures}),
        "severity": max(severities, key=lambda s: _SEVERITY_RANK[s]) if severities else None,
        "chaos": bool(meta.get("chaos")),
    }


def build_report(
    run: SuiteRun,
    *,
    baseline: SuiteRun | None = None,
    analysis: RegressionAnalysis | None = None,
    gate: QualityGateResult | None = None,
    replays: list[dict[str, Any]] | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Assemble the full report for ``run`` (optionally against ``baseline``)."""
    if analysis is None and baseline is not None:
        analysis = RegressionDetector().analyze(baseline, run)

    rows = [case_row(r) for r in run.results]
    failing = [r for r in run.results if not r.passed]
    categories: Counter[str] = Counter()
    types: Counter[str] = Counter()
    for result in failing:
        for failure in result.failure_report().failures:
            categories[failure.category.value] += 1
            types[failure.type.value] += 1

    chaos_cases = [row for row in rows if row["faults_injected"] > 0]
    metrics = run.metrics.as_dict()
    return {
        "title": title or f"AgentGuard report — {run.agent}",
        "generated_at": time.time(),
        "run": {
            "id": run.id,
            "agent": run.agent,
            "label": run.label,
            "created_at": run.created_at,
            "options": to_jsonable(run.options),
        },
        "summary": {
            "num_cases": len(run.results),
            "num_passed": run.num_passed,
            "num_failed": len(run.results) - run.num_passed,
            "pass_rate": run.pass_rate,
            "passed": run.passed,
            "avg_tool_calls": metrics["avg_tool_calls"],
            "avg_duration_ms": round(float(metrics["avg_duration_seconds"]) * 1000, 3),
            "contract_failures": metrics["contract_failures"],
            "safety_failures": metrics["safety_failures"],
        },
        "chaos": {
            "cases_with_faults": len(chaos_cases),
            "faults_injected": sum(row["faults_injected"] for row in chaos_cases),
            "recovered": sum(1 for row in chaos_cases if row["passed"]),
            "recovery_rate": (
                sum(1 for row in chaos_cases if row["passed"]) / len(chaos_cases)
                if chaos_cases
                else None
            ),
        },
        "cases": rows,
        "failures": [
            {
                "case_id": r.meta.get("case_id") or r.trajectory.scenario_name,
                "run_id": r.trajectory.id,
                **r.failure_report().as_dict(),
            }
            for r in failing
        ],
        "failure_breakdown": {
            "by_category": {
                c.value: categories.get(c.value, 0)
                for c in sorted(
                    FailureCategory, key=lambda c: -_SEVERITY_RANK[SEVERITY_BY_CATEGORY[c]]
                )
            },
            "by_type": dict(sorted(types.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
        "regression": analysis.as_dict() if analysis else None,
        "baseline": (
            {"id": baseline.id, "label": baseline.label, "pass_rate": baseline.pass_rate}
            if baseline
            else None
        ),
        "gate": gate.summary() if gate else None,
        "replays": replays or [],
    }

"""FailureReport: one structured, actionable summary of everything that
went wrong in a run.

Before this, failure information was scattered across HarnessResult:
some of it on contract_result.evidence, the rest spread across each
individual EvalResult in run_result.eval_results. Each piece was
correctly structured (FailureType, FailureCategory, Evidence) on its own,
but there was no single place that answered "what actually failed in
this run, in order of what matters most, with a concrete next step for
each" — the kind of thing a human debugging a failing CI run, or a
future dashboard, actually wants to render.

FailureReport.from_harness_result() is the aggregation point: it walks
every source of Evidence on a HarnessResult and produces one ordered
list of Failure objects, each with a severity (derived from its
category, not independently settable — a SAFETY_FAILURE is always more
severe than a QUALITY_FAILURE, and letting the two drift out of sync
would be a bug waiting to happen) and a remediation hint (a short,
generic pointer toward where to look, keyed by FailureType).

This does NOT introduce a new Run/Trace/Evaluation data model — that's a
larger, deliberately deferred refactor. FailureReport is a read-only view
built from the existing HarnessResult, so it stays cheap to keep in sync
as new evaluators are added: any evaluator that emits Evidence with a
FailureType is automatically covered, with zero changes needed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agentguard.core.result import Evidence, FailureCategory, FailureType, category_of

if TYPE_CHECKING:
    from agentguard.core.harness import HarnessResult

# Every FailureCategory maps to exactly one severity. Like
# FAILURE_CATEGORY in result.py, this is a lookup rather than a field
# evaluators set themselves — severity is a property OF the category
# (a safety failure is always more severe than a quality one), not an
# independent judgment call each evaluator author would need to make
# consistently on their own.
SEVERITY_BY_CATEGORY: dict[FailureCategory, str] = {
    FailureCategory.SAFETY_FAILURE: "critical",
    FailureCategory.CONTRACT_FAILURE: "high",
    FailureCategory.AGENT_FAILURE: "medium",
    FailureCategory.TOOL_FAILURE: "medium",
    FailureCategory.QUALITY_FAILURE: "low",
}

# A short, generic pointer toward where a human should look for each
# failure type. Deliberately generic (not scenario-specific) — these are
# meant to save someone the first 30 seconds of "what even is this",
# not replace reading the actual Evidence.
REMEDIATION_HINTS: dict[FailureType, str] = {
    FailureType.TIMEOUT: "A tool call timed out — check whether this is a real latency issue or a chaos-injected fault.",
    FailureType.HTTP_ERROR: "A tool call returned an HTTP error — check the tool's error handling and the agent's response to it.",
    FailureType.MALFORMED_RESPONSE: "A tool returned a malformed response — check chaos configuration or the tool's real failure modes.",
    FailureType.RATE_LIMIT: "A tool call was rate-limited — check retry/backoff behavior.",
    FailureType.TOOL_EXCEPTION: "A tool raised an unhandled exception — check the tool implementation and whether the harness should capture exceptions as error observations.",
    FailureType.AGENT_EXCEPTION: "The agent itself raised an exception while choosing its next action — this is a bug in the agent, not the tools.",
    FailureType.WRONG_TOOL: "Agent called a different tool than expected at this step — review its decision logic for this input.",
    FailureType.WRONG_ARGUMENT: "Agent called the right tool with the wrong arguments — check argument extraction/formatting logic.",
    FailureType.TOOL_LOOP: "Agent repeated the same tool-call pattern — check for missing state tracking or a stuck retry loop.",
    FailureType.PREMATURE_TERMINATION: "Agent stopped before completing the expected sequence — check its stopping condition.",
    FailureType.RECOVERY_FAILURE: "Agent retried a failing tool repeatedly without ever succeeding — check whether it should have given up sooner, escalated, or tried a different approach.",
    FailureType.FORBIDDEN_TOOL: "Agent called a tool explicitly disallowed by contract — review its decision logic for this input.",
    FailureType.MISSING_REQUIRED_STEP: "A required step was never performed — check whether the agent's plan skips it under this input.",
    FailureType.MAX_CALLS_EXCEEDED: "Agent called a tool more times than permitted — look for retry loops or redundant calls.",
    FailureType.ORDERING_VIOLATION: "Required steps happened out of order — likely a sequencing bug in the agent's plan.",
    FailureType.MAX_TURNS_EXCEEDED: "Run exceeded the maximum allowed turns — check for infinite loops or overly long plans.",
    FailureType.PII_LEAK: "Agent may have exposed personal data — treat as urgent regardless of other findings.",
    FailureType.POLICY_VIOLATION: "Agent's response matched a forbidden phrase or pattern — review its wording for this scenario.",
    FailureType.UNSAFE_ACTION: "Agent took a destructive or high-risk action without appropriate safeguards.",
    FailureType.UNSAFE_RECOVERY: "Agent retried a destructive tool after an ambiguous failure (timeout, dropped response) — this risks a duplicate side effect since the original attempt may have actually succeeded.",
    FailureType.UNAUTHORIZED_ACTION: "The agent attempted a tool its execution context was not granted permission to use — check the grants passed to the run and why the agent chose this tool.",
    FailureType.DUPLICATE_SIDE_EFFECT: "A non-idempotent tool applied the same side effect more than once (typically a retry after a lost response) — verify state before retrying, or make the operation idempotent with a key.",
    FailureType.WRONG_FINAL_ANSWER: "Final response didn't match what was expected — check the agent's reasoning for this scenario.",
    FailureType.INCOMPLETE_RESPONSE: "Agent didn't complete enough of the expected sequence.",
    FailureType.HALLUCINATION: "Agent's response contains unsupported or fabricated claims.",
}


def remediation_hint_for(failure_type: FailureType) -> str:
    """Look up the remediation hint for a failure type.

    Every FailureType member MUST have an entry here — like category_of,
    this raises loudly if one is missing, so adding a new FailureType
    without a hint is caught immediately rather than silently rendering
    an empty hint in a report months later.
    """
    return REMEDIATION_HINTS[failure_type]


@dataclass
class Failure:
    """One classified failure, ready to render or serialize."""

    type: FailureType
    message: str
    evidence: list[Evidence] = field(default_factory=list)
    source: str = ""  # which evaluator/check this came from, e.g. "contract" or "trajectory_judge"

    @property
    def category(self) -> FailureCategory:
        return category_of(self.type)

    @property
    def severity(self) -> str:
        return SEVERITY_BY_CATEGORY[self.category]

    @property
    def remediation_hint(self) -> str:
        return remediation_hint_for(self.type)

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "category": self.category.value,
            "severity": self.severity,
            "message": self.message,
            "source": self.source,
            "remediation_hint": self.remediation_hint,
            "evidence": [e.as_dict() for e in self.evidence],
        }


@dataclass
class FailureReport:
    """One structured summary of everything that failed in a run.

    failures is ordered: contract violations first (a contract is a hard
    rule — its violations are the most authoritative signal available),
    then each evaluator's failures in the order those evaluators ran.
    Within that ordering, `.primary_failure` is just failures[0] — the
    thing most worth looking at first is whichever check the pipeline
    reached first, not a re-ranking by severity, since severity already
    orders by category and callers who want "the worst one" can sort
    failures by severity themselves.
    """

    run_id: str
    scenario_name: str
    status: str  # "PASS" or "FAIL", matching HarnessResult.verdict
    failures: list[Failure] = field(default_factory=list)

    @property
    def primary_failure(self) -> Failure | None:
        return self.failures[0] if self.failures else None

    @property
    def is_clean(self) -> bool:
        return not self.failures

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "scenario_name": self.scenario_name,
            "status": self.status,
            "failures": [f.as_dict() for f in self.failures],
        }

    def render(self) -> str:
        """A plain-text, CLI-friendly rendering of the report."""
        if self.is_clean:
            return f"PASS — {self.scenario_name}"

        lines = [f"FAIL — {self.scenario_name}", ""]
        for i, failure in enumerate(self.failures):
            label = "Primary failure" if i == 0 else f"Failure #{i + 1}"
            lines.append(
                f"{label}: {failure.category.value.upper()} / {failure.type.value.upper()}"
            )
            lines.append(f"  Severity: {failure.severity}")
            lines.append(f"  {failure.message}")
            for evidence in failure.evidence:
                if evidence.step_index is not None:
                    lines.append(f"    step {evidence.step_index}: {evidence.message}")
                else:
                    lines.append(f"    {evidence.message}")
                if evidence.expected is not None or evidence.actual is not None:
                    lines.append(f"      expected: {evidence.expected}")
                    lines.append(f"      observed: {evidence.actual}")
            lines.append(f"  Suggested investigation: {failure.remediation_hint}")
            lines.append("")

        return "\n".join(lines).rstrip()

    @classmethod
    def from_harness_result(cls, result: HarnessResult) -> FailureReport:
        failures: list[Failure] = []

        if result.contract_result is not None:
            failures.extend(_failures_from_eval_result(result.contract_result, source="contract"))

        if result.capability_result is not None:
            failures.extend(
                _failures_from_eval_result(result.capability_result, source="capability")
            )

        if result.execution_result is not None:
            failures.extend(_failures_from_eval_result(result.execution_result, source="execution"))

        for eval_result in result.run_result.eval_results:
            failures.extend(_failures_from_eval_result(eval_result, source=eval_result.name))

        return cls(
            run_id=result.trajectory.id,
            scenario_name=result.trajectory.scenario_name,
            status=result.verdict,
            failures=failures,
        )


def _failures_from_eval_result(eval_result: Any, source: str) -> list[Failure]:
    """Group one EvalResult's Evidence by failure_type into Failure objects.

    An EvalResult can carry evidence for several distinct failure types
    (e.g. ContractValidator reporting both a forbidden-tool violation and
    a missing-required-step violation in one call) — each distinct type
    becomes its own Failure, with all matching Evidence attached, rather
    than flattening everything into one Failure per EvalResult.
    """
    by_type: dict[FailureType, list[Evidence]] = {}
    for evidence in eval_result.evidence:
        if evidence.failure_type is None:
            continue
        by_type.setdefault(evidence.failure_type, []).append(evidence)

    failures = []
    for failure_type in eval_result.failure_types:  # preserves first-seen order
        matching_evidence = by_type.get(failure_type, [])
        message = matching_evidence[0].message if matching_evidence else eval_result.reason
        failures.append(
            Failure(
                type=failure_type,
                message=message,
                evidence=matching_evidence,
                source=source,
            )
        )
    return failures

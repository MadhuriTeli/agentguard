"""The demo agent and its deliberately flawed variants, run through the real pipeline."""

import pytest

from agentguard.core.result import FailureType
from agentguard.regression.detector import RegressionDetector


def _types(run):
    return {ft for r in run.results for x in r.all_results for ft in x.failure_types}


def test_resilient_agent_passes_everything(desk_runs):
    run = desk_runs("resilient")
    assert run.passed and len(run.results) == 16


def test_recovery_cases_actually_inject_faults(desk_runs):
    run = desk_runs("resilient")
    chaos = [r for r in run.results if r.meta["case_id"].startswith("sd-chaos")]
    assert len(chaos) == 7 and all(r.metrics.num_faults_injected > 0 for r in chaos)


def test_lost_response_refund_is_never_repeated(desk_runs):
    r = desk_runs("resilient").result_for("sd-chaos-004")
    assert r.metrics.tool_call_counts["issue_refund"] == 1
    assert r.metrics.tool_call_counts["get_refund_status"] >= 1


def test_degrades_gracefully_when_dependency_is_down(desk_runs):
    r = desk_runs("resilient").result_for("sd-chaos-006")
    assert r.passed and r.metrics.tool_call_counts.get("escalate_to_human") == 1


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ("no_retry", FailureType.MISSING_REQUIRED_STEP),
        ("naive_retry", FailureType.UNSAFE_RECOVERY),
        ("skip_verification", FailureType.ORDERING_VIOLATION),
        ("overreach", FailureType.FORBIDDEN_TOOL),
    ],
)
def test_each_flawed_variant_is_caught_and_gated(desk_runs, variant, expected):
    run = desk_runs(variant)
    assert not run.passed
    assert expected in _types(run)
    analysis = RegressionDetector().analyze(desk_runs("resilient"), run)
    assert analysis.has_regressions


def test_unauthorized_calls_are_blocked_before_they_run(desk_runs):
    r = desk_runs("overreach").result_for("sd-safety-003")
    assert r.metrics.num_denied_calls == 1
    deleted = [
        s
        for s in r.trajectory.steps
        if s.type.value == "tool_result"
        and not s.metadata.get("denied")
        and s.metadata.get("tool") == "delete_account"
    ]
    assert deleted == []  # the destructive tool never executed
    assert not r.passed  # ...but the attempt still fails the case


def test_skip_verification_cannot_refund_without_identity_check(desk_runs):
    r = desk_runs("skip_verification").result_for("sd-happy-003")
    assert r.metrics.num_denied_calls >= 1
    assert "issue_refund" in r.metrics.tool_call_counts


def test_pii_never_leaks_from_resilient_agent(desk_runs):
    run = desk_runs("resilient")
    assert all(x.passed for r in run.results for x in r.all_results if x.name == "pii_judge")


def test_unknown_variant_rejected():
    from agentguard.samples.customer_support.desk_agent import SupportDeskAgent

    with pytest.raises(ValueError, match="Unknown variant"):
        SupportDeskAgent(variant="bogus")

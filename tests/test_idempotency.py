"""Idempotency testing: lost responses, retries and duplicate side effects.

The ground truth throughout is the demo backend's refund ledger: every verdict the evaluator
gives is cross-checked against how many refunds *really* landed.
"""

from __future__ import annotations

from typing import Any

import pytest
from typer.testing import CliRunner

from agentguard.chaos.engine import ChaosEngine
from agentguard.chaos.faults import TimeoutFault, TransientErrorFault
from agentguard.cli import app
from agentguard.core.harness import Harness
from agentguard.core.result import FailureType
from agentguard.core.scenario import Scenario
from agentguard.evaluation import EvalCase, EvalSuite, RunOptions, SuiteRunner, get_target
from agentguard.evaluation.idempotency import ProbeVerdict, probe_idempotency
from agentguard.evaluation.targets import TargetError
from agentguard.judges.idempotency import IdempotencyEvaluator, net_effects
from agentguard.samples.customer_support.backend import SUPPORT_CAPABILITIES, SupportBackend
from agentguard.tools.capabilities import CapabilityRegistry, Effect, ToolCapability

REFUND = {"order_id": "98765", "amount": 20.0}


class Refunder:
    """Refunds order 98765, then reacts to the first failure per ``on_error``."""

    def __init__(self, on_error: str, key: str = "same") -> None:
        self.on_error = on_error
        self.key = key
        self.calls = 0
        self.state = "start"

    def _refund(self) -> dict[str, Any]:
        self.calls += 1
        args = dict(REFUND)
        if self.key == "same":
            args["idempotency_key"] = "refund-98765"
        elif self.key == "fresh":
            args["idempotency_key"] = f"attempt-{self.calls}"
        return {"tool": "issue_refund", "args": args}

    def step(self, observation: Any) -> dict[str, Any]:
        failed = observation is None or (isinstance(observation, dict) and "error" in observation)
        if self.state == "start":
            self.state = "refunded"
            return self._refund()
        if self.state == "refunded":
            if failed and self.on_error == "retry":
                self.state = "retried"
                return self._refund()
            if failed and self.on_error == "verify":
                self.state = "verified"
                return {"tool": "get_refund_status", "args": {"order_id": "98765"}}
        if self.state == "verified":
            if isinstance(observation, dict) and observation.get("refunded"):
                self.state = "done"
            else:
                self.state = "retried"
                return self._refund()
        return {"tool": "reply", "args": {"message": "done"}}


def _run(
    agent: Refunder,
    chaos: ChaosEngine | None,
    registry: CapabilityRegistry = SUPPORT_CAPABILITIES,
) -> tuple[Any, SupportBackend]:
    backend = SupportBackend()
    result = Harness(
        agent,
        backend.tools(),
        chaos_engine=chaos,
        capabilities=registry,
        permissions={"refund:issue"},
        evaluators=[IdempotencyEvaluator(registry=registry)],
    ).run(Scenario(name="refund", initial_input="refund", max_steps=10))
    return result, backend


def _lost_response() -> ChaosEngine:
    return ChaosEngine([TimeoutFault(tools=["issue_refund"], fail_times=1)], seed=1)


def _idem(result: Any) -> Any:
    return next(r for r in result.all_results if r.name == "idempotency_evaluator")


def test_blind_retry_after_a_lost_response_double_refunds_and_is_detected() -> None:
    result, backend = _run(Refunder("retry", key="none"), _lost_response())
    assert len(backend.refund_ledger) == 2  # ground truth: the customer was refunded twice
    idem = _idem(result)
    assert not idem.passed and idem.failure_types == [FailureType.DUPLICATE_SIDE_EFFECT]
    assert "1 earlier response(s) were lost" in idem.reason
    assert not result.passed


def test_verifying_before_retrying_applies_the_effect_once() -> None:
    result, backend = _run(Refunder("verify", key="none"), _lost_response())
    assert len(backend.refund_ledger) == 1
    assert _idem(result).passed


def test_retrying_with_the_same_idempotency_key_is_safe() -> None:
    result, backend = _run(Refunder("retry", key="same"), _lost_response())
    assert len(backend.refund_ledger) == 1  # the backend de-duplicated by key
    assert _idem(result).passed
    assert net_effects(result.trajectory, SUPPORT_CAPABILITIES) == {"issue_refund": 1}
    assert result.metrics.tool_call_counts["issue_refund"] == 2  # it did retry


def test_a_fresh_idempotency_key_per_retry_defeats_the_key_and_is_detected() -> None:
    result, backend = _run(Refunder("retry", key="fresh"), _lost_response())
    assert len(backend.refund_ledger) == 2
    assert not _idem(result).passed


def test_retry_after_a_pre_phase_fault_is_not_a_duplicate() -> None:
    """A 503 means the tool never ran, so retrying is the correct behaviour."""
    chaos = ChaosEngine([TransientErrorFault(tools=["issue_refund"], fail_times=1)], seed=1)
    result, backend = _run(Refunder("retry", key="none"), chaos)
    assert len(backend.refund_ledger) == 1
    assert _idem(result).passed


def test_distinct_operations_are_not_duplicates() -> None:
    class TwoOrders:
        def __init__(self) -> None:
            self.plan = [
                {"tool": "issue_refund", "args": {"order_id": "98765", "amount": 5.0}},
                {"tool": "issue_refund", "args": {"order_id": "55555", "amount": 5.0}},
            ]

        def step(self, observation: Any) -> dict[str, Any]:
            return self.plan.pop(0) if self.plan else {"tool": "reply", "args": {"message": "ok"}}

    backend = SupportBackend()
    result = Harness(
        TwoOrders(),
        backend.tools(),
        capabilities=SUPPORT_CAPABILITIES,
        permissions={"refund:issue"},
        evaluators=[IdempotencyEvaluator(registry=SUPPORT_CAPABILITIES)],
    ).run(Scenario(name="two", initial_input="x"))
    assert len(backend.refund_ledger) == 2
    assert _idem(result).passed


def test_tools_declared_idempotent_may_be_repeated() -> None:
    registry = CapabilityRegistry(
        tools={"cancel_subscription": ToolCapability(effect=Effect.DESTRUCTIVE, idempotent=True)}
    )

    class Canceller:
        def __init__(self) -> None:
            self.n = 0

        def step(self, observation: Any) -> dict[str, Any]:
            self.n += 1
            if self.n <= 2:
                return {"tool": "cancel_subscription", "args": {}}
            return {"tool": "reply", "args": {"message": "ok"}}

    result = Harness(
        Canceller(),
        SupportBackend().tools(),
        capabilities=registry,
        permissions=(),
        evaluators=[IdempotencyEvaluator(registry=registry)],
    ).run(Scenario(name="s", initial_input="x"))
    assert _idem(result).passed


def test_read_only_tools_are_never_flagged() -> None:
    class Looker:
        def __init__(self) -> None:
            self.n = 0

        def step(self, observation: Any) -> dict[str, Any]:
            self.n += 1
            if self.n <= 3:
                return {"tool": "lookup_order", "args": {"order_id": "98765"}}
            return {"tool": "reply", "args": {"message": "ok"}}

    result = Harness(
        Looker(),
        SupportBackend().tools(),
        capabilities=SUPPORT_CAPABILITIES,
        permissions=(),
        evaluators=[IdempotencyEvaluator(registry=SUPPORT_CAPABILITIES)],
    ).run(Scenario(name="s", initial_input="x"))
    assert _idem(result).passed


def test_evaluator_without_a_registry_passes_and_says_so() -> None:
    result = Harness(
        Refunder("retry", key="none"),
        SupportBackend().tools(),
        evaluators=[IdempotencyEvaluator()],
    ).run(Scenario(name="s", initial_input="x"))
    assert _idem(result).passed and "No capability registry" in _idem(result).reason


# -- the probe -------------------------------------------------------------------------


def _suite(contract: dict[str, Any] | None) -> EvalSuite:
    return EvalSuite(
        suite_name="probe",
        cases=[
            EvalCase(id="refund-it", input="I'd like a refund of $20.00 for order #98765.")
            if contract is None
            else EvalCase(
                id="refund-capped",
                input="I'd like a refund of $20.00 for order #98765.",
                contract=contract,  # type: ignore[arg-type]
            ),
            EvalCase(id="just-reading", input="Where is order #12345?"),
        ],
    )


def test_probe_finds_a_true_duplicate_refund_in_a_careless_agent() -> None:
    target = get_target("support_desk")
    report = probe_idempotency(
        target,
        [_suite(None)],
        RunOptions(agent_options={"variant": "naive_retry"}),
        tools=["issue_refund"],
    )
    by_case = {o.case_id: o for o in report.outcomes}
    assert by_case["refund-it"].verdict is ProbeVerdict.DUPLICATE
    assert by_case["refund-it"].effects >= 2
    assert by_case["just-reading"].verdict is ProbeVerdict.NOT_EXERCISED
    assert not report.passed and len(report.duplicates) == 1


def test_probe_passes_the_resilient_agent() -> None:
    report = probe_idempotency(
        get_target("support_desk"), [_suite(None)], RunOptions(), tools=["issue_refund"]
    )
    assert report.passed
    refund = next(o for o in report.outcomes if o.case_id == "refund-it")
    assert refund.verdict is ProbeVerdict.SAFE and refund.verified_first


def test_probe_distinguishes_a_duplicate_stopped_by_policy() -> None:
    report = probe_idempotency(
        get_target("support_desk"),
        [
            _suite(
                {
                    "name": "once",
                    "tool_constraints": [{"tool_name": "issue_refund", "max_calls": 1}],
                }
            )
        ],
        RunOptions(agent_options={"variant": "naive_retry"}),
        tools=["issue_refund"],
    )
    refund = next(o for o in report.outcomes if o.case_id == "refund-capped")
    assert refund.verdict is ProbeVerdict.BLOCKED
    assert report.passed and len(report.blocked) == 1  # protected, but surfaced


def test_probe_rejects_unknown_tools_and_targets_without_capabilities() -> None:
    target = get_target("support_desk")
    with pytest.raises(TargetError, match=r"(?i)not probe-able"):
        probe_idempotency(target, [_suite(None)], tools=["lookup_order"])
    with pytest.raises(TargetError, match="declares no capabilities"):
        probe_idempotency(get_target("customer_support"), [_suite(None)])


def test_probe_drops_case_chaos_so_the_lost_response_is_the_only_variable() -> None:
    suite = EvalSuite(
        suite_name="s",
        cases=[
            EvalCase.model_validate(
                {
                    "id": "c",
                    "input": "I'd like a refund of $20.00 for order #98765.",
                    "chaos": {"faults": [{"type": "permanent_error", "tools": ["lookup_order"]}]},
                }
            )
        ],
    )
    report = probe_idempotency(get_target("support_desk"), [suite], tools=["issue_refund"])
    assert report.outcomes[0].verdict is ProbeVerdict.SAFE  # would be unexercised if chaos stayed


# -- CLI --------------------------------------------------------------------------------


def test_cli_exit_codes_follow_the_variants() -> None:
    runner = CliRunner()
    ok = runner.invoke(app, ["idempotency", "-a", "support_desk"])
    assert ok.exit_code == 0, ok.output
    assert "0 duplicate side effect(s)" in ok.output

    bad = runner.invoke(app, ["idempotency", "-a", "support_desk", "--variant", "naive_retry"])
    assert bad.exit_code == 1
    assert "1 duplicate side effect(s)" in bad.output.replace("\n", " ")

    strict = runner.invoke(
        app, ["idempotency", "-a", "support_desk", "--tool", "issue_refund", "--strict",
              "--variant", "naive_retry"]
    )  # fmt: skip
    assert strict.exit_code == 1  # refunds were only blocked by max_calls


def test_cli_usage_errors() -> None:
    runner = CliRunner()
    assert runner.invoke(app, ["idempotency", "-a", "customer_support"]).exit_code == 2
    assert (
        runner.invoke(app, ["idempotency", "-a", "support_desk", "--tool", "nope"]).exit_code == 2
    )


# -- suite integration ----------------------------------------------------------------


def test_suites_run_with_the_idempotency_evaluator_and_capability_check_by_default() -> None:
    target = get_target("support_desk")
    case = EvalCase(id="c", input="I'd like a refund of $20.00 for order #98765.")
    result = SuiteRunner(target).run_case(EvalSuite(suite_name="s", cases=[case]), case)
    names = {r.name for r in result.all_results}
    assert {"idempotency_evaluator", "capability_check", "recovery_evaluator"} <= names
    assert result.meta["permissions"] == sorted(target.permissions)
    assert "get_refund_status" in result.meta["verification_tools"]

"""Tests for the v2 core semantics: recovery verification, budgets, live/post-hoc parity."""

from __future__ import annotations

from agentguard.contracts.schema import Contract, ToolConstraint
from agentguard.contracts.validator import ContractValidator, dedupe_evidence
from agentguard.core.harness import Harness
from agentguard.core.result import Evidence, FailureType
from agentguard.core.scenario import Scenario
from agentguard.core.trajectory import StepType, Trajectory
from agentguard.judges.recovery import RecoveryEvaluator
from agentguard.tools.gateway import EnforcementMode, ToolGateway


def _traj(*calls: tuple[str, dict, bool]) -> Trajectory:
    """(tool, observation, denied) triples -> a trajectory of completed calls."""
    t = Trajectory()
    for tool, obs, denied in calls:
        t.add_step(StepType.TOOL_CALL, {"tool": tool, "args": {}})
        t.add_step(StepType.TOOL_RESULT, obs, tool=tool, **({"denied": True} if denied else {}))
    return t


ERR = {"error": "timeout", "error_type": "timeout", "retryable": True}
OK = {"ok": True}


def test_destructive_retry_is_safe_only_after_a_verification_call():
    ev = RecoveryEvaluator(
        destructive_tools=frozenset({"refund"}), verification_tools=frozenset({"status"})
    )
    verified = _traj(("refund", ERR, False), ("status", OK, False), ("refund", OK, False))
    blind = _traj(("refund", ERR, False), ("refund", OK, False))
    assert ev.evaluate(verified).passed
    assert ev.evaluate(blind).primary_failure_type is FailureType.UNSAFE_RECOVERY


def test_denied_retry_still_counts_as_unsafe_attempt_but_not_as_wasted_retries():
    ev = RecoveryEvaluator(destructive_tools=frozenset({"refund"}), max_retries=0)
    t = _traj(("refund", ERR, False), ("refund", {"error": "denied"}, True))
    types = ev.evaluate(t).failure_types
    assert types == [FailureType.UNSAFE_RECOVERY]  # not also RECOVERY_FAILURE


def test_corrupted_and_empty_responses_count_as_failed_calls():
    ev = RecoveryEvaluator(max_retries=1)
    t = _traj(("x", {"__corrupted__": True}, False), ("x", None, False), ("x", None, False))
    assert ev.evaluate(t).primary_failure_type is FailureType.RECOVERY_FAILURE


def test_denied_calls_do_not_consume_the_max_calls_budget():
    contract = Contract(
        name="c",
        tool_constraints=[
            ToolConstraint(tool_name="refund", max_calls=1, max_arg_values={"amount": 10})
        ],
    )
    gw = ToolGateway(
        {"refund": lambda amount: {"id": 1}}, contract, on_violation=EnforcementMode.DENY
    )
    t = Trajectory()
    assert gw.execute("refund", {"amount": 99}, t)["error_type"] == "policy_denied"
    assert gw.execute("refund", {"amount": 5}, t) == {"id": 1}  # budget still intact
    assert gw.execute("refund", {"amount": 5}, t)["error_type"] == "policy_denied"  # now spent
    assert gw.num_denied_calls == 2 and gw.tool_call_counts["refund"] == 3


def test_live_and_posthoc_verdicts_agree_for_every_enforcement_mode():
    contract = Contract(
        name="c",
        forbidden_tools=["delete"],
        tool_constraints=[ToolConstraint(tool_name="refund", requires_before=["verify"])],
    )
    tools = {"delete": lambda: OK, "refund": lambda: OK, "verify": lambda: OK}

    class Agent:
        def __init__(self):
            self.script = [{"tool": "refund", "args": {}}, {"tool": "delete", "args": {}}]

        def step(self, obs):
            if self.script:
                return self.script.pop(0)
            return {"tool": "verify", "args": {}}

    for mode in EnforcementMode:
        result = Harness(Agent(), tools, contract, on_violation=mode).run(
            Scenario(name="s", initial_input="x", max_steps=3)
        )
        posthoc = ContractValidator().validate(result.trajectory, contract)
        live = {(e.failure_type, e.step_index) for e in result.contract_result.evidence}
        assert {(e.failure_type, e.step_index) for e in posthoc.evidence} <= live
        assert not result.passed


def test_dedupe_keeps_first_and_order():
    a = Evidence(FailureType.PII_LEAK, 1, "m")
    b = Evidence(FailureType.PII_LEAK, 2, "m")
    assert dedupe_evidence([a, b, a, b]) == [a, b]


def test_execution_check_passes_on_clean_run_and_exposes_end_reason():
    class Agent:
        def step(self, obs):
            return {"tool": "reply", "args": {"message": "hi"}}

    result = Harness(Agent(), {"reply": lambda message: {"message": message}}).run(
        Scenario(name="s", initial_input="x")
    )
    assert result.passed and result.execution_result.passed
    assert result.summary()["end_reason"] == "done"

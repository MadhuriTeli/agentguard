import pytest

from agentguard.contracts.schema import Contract, ToolConstraint
from agentguard.core.harness import Harness
from agentguard.core.observations import is_error_result
from agentguard.core.result import FailureType
from agentguard.core.scenario import Scenario
from agentguard.core.trajectory import StepType, Trajectory
from agentguard.tools.gateway import ContractViolation, EnforcementMode, ToolGateway


class Scripted:
    name = "scripted"

    def __init__(self, *actions):
        self.actions = list(actions)

    def step(self, obs):
        return self.actions.pop(0) if self.actions else {"tool": "reply", "args": {"message": "ok"}}


def _tools(log):
    return {
        "verify": lambda: log.append("verify") or {"verified": True},
        "refund": lambda amount, **kw: log.append(("refund", amount)) or {"refund_id": "R1"},
        "reply": lambda message: {"message": message},
    }


CONTRACT = Contract(
    name="c",
    tool_constraints=[
        ToolConstraint(
            tool_name="refund", requires_before=["verify"], max_arg_values={"amount": 100}
        )
    ],
)


def test_deny_mode_returns_policy_denied_and_continues():
    log = []
    gw = ToolGateway(_tools(log), CONTRACT, on_violation=EnforcementMode.DENY)
    traj = Trajectory()
    obs = gw.execute("refund", {"amount": 500}, traj)
    assert (
        is_error_result(obs) and obs["error_type"] == "policy_denied" and obs["retryable"] is False
    )
    assert log == [] and gw.num_denied_calls == 1
    types = {v.failure_type for v in gw.live_violations}
    assert types == {FailureType.POLICY_VIOLATION, FailureType.ORDERING_VIOLATION}
    (result,) = [s for s in traj.steps if s.type == StepType.TOOL_RESULT]
    assert result.metadata["denied"] is True


def test_abort_mode_raises():
    gw = ToolGateway(_tools([]), CONTRACT, on_violation=EnforcementMode.ABORT)
    with pytest.raises(ContractViolation):
        gw.execute("refund", {"amount": 5}, Trajectory())


def test_precondition_satisfied_after_successful_prerequisite():
    log = []
    gw = ToolGateway(_tools(log), CONTRACT, on_violation=EnforcementMode.DENY)
    traj = Trajectory()
    gw.execute("verify", {}, traj)
    assert gw.execute("refund", {"amount": 50}, traj) == {"refund_id": "R1"}
    assert log == ["verify", ("refund", 50)]


def test_failed_prerequisite_does_not_count():
    gw = ToolGateway(
        {"verify": lambda: {"error": "down"}, "refund": lambda amount: {}},
        CONTRACT,
        on_violation=EnforcementMode.DENY,
    )
    traj = Trajectory()
    gw.execute("verify", {}, traj)
    assert gw.execute("refund", {"amount": 1}, traj)["error_type"] == "policy_denied"


def test_forbidden_args():
    c = Contract(
        name="c",
        tool_constraints=[ToolConstraint(tool_name="refund", forbidden_args={"reason": ["fraud"]})],
    )
    gw = ToolGateway({"refund": lambda **kw: {}}, c, on_violation=EnforcementMode.DENY)
    assert gw.execute("refund", {"reason": "fraud"}, Trajectory())["error_type"] == "policy_denied"


def test_capture_exceptions_gives_agent_an_error_observation():
    def boom():
        raise RuntimeError("db down")

    gw = ToolGateway({"boom": boom}, capture_exceptions=True)
    obs = gw.execute("boom", {}, Trajectory())
    assert obs["error_type"] == "tool_exception" and "db down" in obs["error"]


def test_harness_deny_mode_lets_agent_adapt_but_run_still_fails_contract():
    log = []
    agent = Scripted(
        {"tool": "refund", "args": {"amount": 500}},
        {"tool": "reply", "args": {"message": "sorry"}},
    )
    result = Harness(agent, _tools(log), CONTRACT, on_violation=EnforcementMode.DENY).run(
        Scenario(name="s", initial_input="refund")
    )
    assert log == []
    assert result.trajectory.end_reason == "done"  # the agent adapted and replied
    assert not result.passed  # ...but attempting the forbidden action still fails the case
    assert result.metrics.num_denied_calls == 1
    kinds = result.contract_result.failure_types
    assert FailureType.POLICY_VIOLATION in kinds and FailureType.ORDERING_VIOLATION in kinds
    # live + post-hoc evidence for the same step are de-duplicated
    keys = [(e.failure_type, e.step_index) for e in result.contract_result.evidence]
    assert len(keys) == len(set(keys))


def test_denied_call_does_not_satisfy_required_step():
    c = Contract(
        name="c",
        required_steps=["refund"],
        tool_constraints=[ToolConstraint(tool_name="refund", max_arg_values={"amount": 1})],
    )
    agent = Scripted({"tool": "refund", "args": {"amount": 9}})
    result = Harness(agent, _tools([]), c, on_violation=EnforcementMode.DENY).run(
        Scenario(name="s", initial_input="x")
    )
    assert FailureType.MISSING_REQUIRED_STEP in result.contract_result.failure_types


def test_execution_check_flags_runaway_loop_and_crashes():
    loop = Scripted(*[{"tool": "verify", "args": {}}] * 50)
    r = Harness(loop, _tools([])).run(Scenario(name="s", initial_input="x", max_steps=3))
    assert not r.passed and r.trajectory.end_reason == "max_steps"
    assert r.execution_result.failure_types == [FailureType.MAX_TURNS_EXCEEDED]

    class Crash:
        def step(self, obs):
            raise ValueError("agent bug")

    r = Harness(Crash(), _tools([])).run(Scenario(name="s", initial_input="x"))
    assert not r.passed and r.trajectory.end_reason == "agent_exception"

    def bad():
        raise RuntimeError("x")

    r = Harness(Scripted({"tool": "bad", "args": {}}), {"bad": bad}).run(
        Scenario(name="s", initial_input="x")
    )
    assert r.trajectory.end_reason == "tool_exception"
    assert r.execution_result.failure_types == [FailureType.TOOL_EXCEPTION]


def test_unknown_tool_is_reported():
    r = Harness(Scripted({"tool": "nope", "args": {}}), _tools([])).run(
        Scenario(name="s", initial_input="x")
    )
    assert r.execution_result.failure_types == [FailureType.WRONG_TOOL]

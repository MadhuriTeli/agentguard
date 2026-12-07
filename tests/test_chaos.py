import pytest

from agentguard.chaos.engine import ChaosEngine
from agentguard.chaos.faults import (
    LatencyFault,
    MalformedResponseFault,
    PermanentErrorFault,
    RateLimitFault,
    TimeoutFault,
    ToolErrorFault,
    TransientErrorFault,
)
from agentguard.chaos.spec import PROFILES, ChaosConfigError, ChaosSpec, FaultSpec, load_chaos
from agentguard.contracts.schema import Contract
from agentguard.core.harness import Harness
from agentguard.core.observations import is_retryable
from agentguard.core.scenario import Scenario
from agentguard.core.trajectory import StepType, Trajectory
from agentguard.tools.gateway import ToolGateway


def _traj() -> Trajectory:
    return Trajectory(agent_name="a", scenario_name="s")


def test_fail_times_is_per_tool_then_recovers():
    engine = ChaosEngine([TransientErrorFault(fail_times=2)], seed=1)
    t = _traj()
    results = [engine.before_call("a", t) for _ in range(3)] + [engine.before_call("b", t)]
    assert [r is not None for r in results] == [True, True, False, True]


def test_pre_fault_error_is_retryable_and_structured():
    obs = TransientErrorFault().apply(None)
    assert obs["error_type"] == "service_unavailable" and is_retryable(obs)
    assert not is_retryable(PermanentErrorFault().apply(None))
    assert RateLimitFault(retry_after_seconds=2).apply(None)["retry_after_seconds"] == 2


def test_tool_filter_and_exclusions():
    f = TransientErrorFault(tools=["x"], exclude_tools=["y"])
    assert f.applies_to("x") and not f.applies_to("z") and not f.applies_to("y")
    assert not TransientErrorFault(exclude_tools=["reply"]).applies_to("reply")


def test_same_seed_same_schedule():
    def schedule(seed):
        engine = ChaosEngine([ToolErrorFault(probability=0.5)], seed=seed)
        return [engine.maybe_inject({"ok": 1}, _traj(), tool="t") for _ in range(30)]

    assert schedule(7) == schedule(7)
    assert schedule(7) != schedule(8)


def test_latency_fault_uses_injected_sleeper():
    slept = []
    fault = LatencyFault(probability=1.0, delay_seconds=3, sleeper=slept.append)
    assert fault.apply({"a": 1}) == {"a": 1} and slept == [3]


def test_malformed_flags_dicts_and_nulls_others():
    assert MalformedResponseFault().apply({"a": 1})["__corrupted__"] is True
    assert MalformedResponseFault().apply("text") is None


def test_pre_fault_skips_the_tool_post_fault_runs_it():
    calls = []
    tools = {"t": lambda: calls.append(1) or {"ok": True}}

    gw = ToolGateway(tools, chaos_engine=ChaosEngine([TransientErrorFault()]))
    out = gw.execute("t", {}, _traj())
    assert calls == [] and out["error_type"] == "service_unavailable"

    gw = ToolGateway(tools, chaos_engine=ChaosEngine([TimeoutFault()]))
    out = gw.execute("t", {}, _traj())
    assert calls == [1] and out["error_type"] == "timeout"  # side effect happened, response lost


def test_fault_steps_record_tool_and_phase():
    traj = _traj()
    ToolGateway({"t": dict}, chaos_engine=ChaosEngine([TimeoutFault()])).execute("t", {}, traj)
    (step,) = [s for s in traj.steps if s.type == StepType.FAULT_INJECTED]
    assert step.content["tool"] == "t" and step.content["phase"] == "post"


def test_spec_builds_engine_and_excludes_reply_by_default():
    spec = ChaosSpec(faults=[FaultSpec(type="transient_error", fail_times=1)])
    engine = spec.build()
    assert not engine.faults[0].applies_to("reply")
    assert ChaosSpec(faults=spec.faults, include_reply=True).build().faults[0].applies_to("reply")


def test_spec_rejects_unknown_type_and_params():
    with pytest.raises(ChaosConfigError, match="Unknown fault type"):
        ChaosSpec(faults=[FaultSpec(type="nope")]).build()
    with pytest.raises(ChaosConfigError, match="unknown parameter"):
        ChaosSpec(faults=[FaultSpec(type="timeout", bogus=1)]).build()


def test_load_chaos_profile_file_dict_and_errors(tmp_path):
    assert load_chaos("flaky_tools") is PROFILES["flaky_tools"]
    path = tmp_path / "c.json"
    path.write_text('{"faults": [{"type": "timeout"}]}')
    assert load_chaos(str(path)).faults[0].type == "timeout"
    assert load_chaos({"faults": []}).faults == []
    with pytest.raises(ChaosConfigError):
        load_chaos("does-not-exist")
    path.write_text("{not json")
    with pytest.raises(ChaosConfigError):
        load_chaos(str(path))


def test_every_builtin_profile_builds():
    for spec in PROFILES.values():
        assert spec.build().faults


def test_chaos_through_harness_is_reproducible_end_to_end():
    class Agent:
        def step(self, obs):
            return {"tool": "reply", "args": {"message": "x"}}

    def run():
        h = Harness(
            Agent(),
            {"reply": lambda message: {"message": message}},
            contract=Contract(name="c"),
            chaos_engine=ChaosEngine([ToolErrorFault(probability=1.0)], seed=3),
        )
        return h.run(Scenario(name="s", initial_input="hi"))

    a, b = run(), run()
    assert a.metrics.num_faults_injected == b.metrics.num_faults_injected == 1

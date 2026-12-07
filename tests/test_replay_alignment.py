from agentguard.chaos.engine import ChaosEngine
from agentguard.chaos.faults import TimeoutFault, TransientErrorFault
from agentguard.core.harness import Harness
from agentguard.core.replay import DeterministicFaultSchedule, ReplaySession
from agentguard.core.scenario import Scenario
from agentguard.core.trajectory import StepType, Trajectory
from agentguard.evaluation.replay import replay_stored_run
from agentguard.evaluation.targets import get_target


def test_tool_alignment_survives_extra_calls_execution_alignment_does_not():
    # Original: a(fault) b(none) a(none). Patched agent inserts an extra call to c first.
    t = Trajectory()
    for tool, faulted in (("a", True), ("b", False), ("a", False)):
        t.add_step(StepType.TOOL_CALL, {"tool": tool, "args": {}})
        if faulted:
            t.add_step(
                StepType.FAULT_INJECTED,
                {"fault": "f", "tool": tool, "phase": "post", "mutated": "X"},
            )
        t.add_step(StepType.TOOL_RESULT, "X" if faulted else "ok", tool=tool)

    def replay_calls(alignment):
        s = DeterministicFaultSchedule.from_trajectory(t, alignment)
        out = []
        for tool in ("c", "a", "b", "a"):
            out.append(s.maybe_inject("ok", Trajectory(), tool=tool))
        return out

    assert replay_calls("tool") == ["ok", "X", "ok", "ok"]  # a#0 still gets the fault
    assert (
        replay_calls("execution") == ["ok", "ok", "ok", "ok"] or replay_calls("execution")[0] == "X"
    )
    assert replay_calls("execution")[1] != "X"  # shifted by the extra call


def test_denied_results_do_not_consume_batches():
    t = Trajectory()
    t.add_step(StepType.TOOL_CALL, {"tool": "a"})
    t.add_step(StepType.TOOL_RESULT, {"error": "denied"}, tool="a", denied=True)
    t.add_step(StepType.TOOL_CALL, {"tool": "a"})
    t.add_step(StepType.FAULT_INJECTED, {"fault": "f", "mutated": "X"})
    t.add_step(StepType.TOOL_RESULT, "X", tool="a")
    assert len(DeterministicFaultSchedule.from_trajectory(t)._batches) == 1


def test_pre_fault_replays_without_running_the_tool():
    calls = []
    tools = {
        "t": lambda: calls.append(1) or {"ok": 1},
        "reply": lambda message: {"message": message},
    }

    class Agent:
        def __init__(self):
            self.n = 0

        def step(self, obs):
            self.n += 1
            return (
                {"tool": "t", "args": {}}
                if self.n == 1
                else {"tool": "reply", "args": {"message": "m"}}
            )

    orig = Harness(
        Agent(), tools, chaos_engine=ChaosEngine([TransientErrorFault(tools=["t"])])
    ).run(Scenario(name="s", initial_input="x"))
    assert calls == []
    result = ReplaySession(Agent(), tools).replay(orig)
    assert calls == [] and result.deterministic and result.outcome == "stable"


def test_outcomes_and_as_dict():
    from agentguard.core.replay import ReplayResult

    t = Trajectory(scenario_name="sc")

    def mk(o, r):
        return ReplayResult(t, t, o, r, [])

    assert mk(False, True).outcome == "fixed"
    assert mk(False, False).outcome == "reproduced"
    assert mk(True, True).outcome == "stable"
    assert mk(True, False).outcome == "regressed"
    d = mk(False, True).as_dict()
    assert d["scenario_name"] == "sc" and d["deterministic"] is True


def test_replay_longer_or_shorter_run_is_a_divergence():
    a, b = Trajectory(), Trajectory()
    a.add_step(StepType.MESSAGE, "x")
    b.add_step(StepType.MESSAGE, "x")
    b.add_step(StepType.MESSAGE, "extra")
    d = ReplaySession._diff(a, b)
    assert [x.step_index for x in d] == [1]


def test_stored_run_replay_proves_the_fix_with_the_real_agent(desk_runs):
    bad = desk_runs("naive_retry").result_for("sd-chaos-004")
    assert bad is not None and not bad.passed
    target = get_target("support_desk")
    same = replay_stored_run(bad, target, agent_options={"variant": "naive_retry"})
    assert same.outcome == "reproduced" and same.deterministic
    fixed = replay_stored_run(bad, target, agent_options={"variant": "resilient"})
    assert fixed.outcome == "fixed" and not fixed.deterministic
    # timeout fault landed on the first issue_refund even though the patched agent
    # makes different calls around it
    assert fixed.replayed_run.metrics.tool_call_counts["issue_refund"] == 1
    assert fixed.replayed_run.metrics.num_faults_injected == 1


def test_timeout_fault_is_the_dangerous_one():
    ledger = []
    tools = {"refund": lambda: ledger.append(1) or {"refund_id": "R"}}
    from agentguard.tools.gateway import ToolGateway

    gw = ToolGateway(tools, chaos_engine=ChaosEngine([TimeoutFault()]))
    out = gw.execute("refund", {}, Trajectory())
    assert out["error_type"] == "timeout" and ledger == [1]

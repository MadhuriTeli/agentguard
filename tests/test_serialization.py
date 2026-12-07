import json

from agentguard.core.harness import Harness, HarnessResult
from agentguard.core.result import EvalResult, Evidence, FailureType, RunResult, Verdict
from agentguard.core.scenario import Scenario
from agentguard.core.serde import to_jsonable
from agentguard.core.trajectory import StepType, Trajectory
from agentguard.judges.rule_judge import RuleJudge


def test_to_jsonable_never_raises_on_odd_values():
    class Odd:
        def __repr__(self):
            return "<odd>"

    out = to_jsonable(
        {"a": {1, 2}, "b": Odd(), "c": float("nan"), "d": (1, 2), "e": StepType.ERROR}
    )
    json.dumps(out)
    assert out["b"] == "<odd>" and out["c"] == "nan" and out["e"] == "error"


def test_evidence_and_evalresult_roundtrip():
    r = EvalResult(
        name="x",
        verdict=Verdict.FAIL,
        score=0.5,
        reason="why",
        details={"k": [1]},
        evidence=[Evidence(FailureType.PII_LEAK, 3, "m", "e", {"a": 1})],
    )
    back = EvalResult.from_dict(json.loads(json.dumps(r.to_dict())))
    assert back == r
    run = RunResult("t", "a", "s", [r])
    assert RunResult.from_dict(run.to_dict()) == run


def test_trajectory_roundtrip():
    t = Trajectory(agent_name="a", scenario_name="s", initial_input="hi")
    t.add_step(StepType.TOOL_CALL, {"tool": "x", "args": {"n": 1}}, extra=True)
    t.finish(True, "done")
    back = Trajectory.from_dict(json.loads(json.dumps(t.to_dict())))
    assert back.id == t.id and back.end_reason == "done" and back.success is True
    assert back.steps[0].metadata == {"extra": True} and back.steps[0].type == StepType.TOOL_CALL


def test_harness_result_roundtrip_preserves_verdict_and_reports():
    class A:
        def step(self, obs):
            return {"tool": "reply", "args": {"message": "we guarantee it"}}

    res = Harness(
        A(),
        {"reply": lambda message: {"message": message}},
        evaluators=[RuleJudge(forbidden_patterns=[r"guarantee"])],
    ).run(Scenario(name="s", initial_input="hi"))
    res.meta["case_id"] = "s"
    assert not res.passed

    back = HarnessResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert back.verdict == res.verdict == "FAIL"
    assert back.meta == {"case_id": "s"}
    assert back.failure_report().as_dict()["failures"] == res.failure_report().as_dict()["failures"]
    assert back.metrics == res.metrics
    assert [r.name for r in back.all_results] == [r.name for r in res.all_results]

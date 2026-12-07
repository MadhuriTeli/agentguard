import json
import sqlite3

import pytest

from agentguard.evaluation.suite_run import SuiteRun
from agentguard.storage import NotFoundError, SQLiteRunRepository, redact


@pytest.fixture
def repo(tmp_path):
    return SQLiteRunRepository(tmp_path / "t.db")


def test_roundtrip_preserves_every_result(repo, desk_runs):
    run = desk_runs("resilient")
    repo.save_suite_run(run)
    back = repo.get_suite_run(run.id)
    assert back.agent == run.agent and len(back.results) == len(run.results)
    assert [r.verdict for r in back.results] == [r.verdict for r in run.results]
    assert back.results[0].meta["case_id"] == run.results[0].meta["case_id"]
    assert back.metrics.as_dict()["pass_rate"] == run.metrics.as_dict()["pass_rate"]


def test_latest_prefix_and_not_found(repo, desk_runs):
    a = desk_runs("resilient")
    repo.save_suite_run(a)
    assert repo.get_suite_run("latest").id == a.id
    assert repo.get_suite_run(a.id[:5]).id == a.id
    with pytest.raises(NotFoundError):
        repo.get_suite_run("zzzz")
    with pytest.raises(NotFoundError):
        SQLiteRunRepository(":memory:").get_suite_run("latest")


def test_ambiguous_prefix_rejected(repo):
    repo.save_suite_run(SuiteRun(agent="a", id="abc111"))
    repo.save_suite_run(SuiteRun(agent="a", id="abc222"))
    with pytest.raises(NotFoundError, match="ambiguous"):
        repo.get_suite_run("abc")


def test_like_wildcards_in_refs_are_escaped(repo):
    repo.save_suite_run(SuiteRun(agent="a", id="abc111"))
    with pytest.raises(NotFoundError):
        repo.get_suite_run("%")
    with pytest.raises(NotFoundError):
        repo.get_suite_run("a_c")


def test_get_run_by_trajectory_id_and_prefix(repo, desk_runs):
    run = desk_runs("resilient")
    repo.save_suite_run(run)
    rid = run.results[3].trajectory.id
    stored = repo.get_run(rid)
    assert stored.suite_run_id == run.id and stored.result.trajectory.id == rid
    assert repo.get_run(rid[:12]).result.trajectory.id == rid
    with pytest.raises(NotFoundError):
        repo.get_run("nope")


def test_baselines_and_prune_never_deletes_baseline(repo):
    for i in range(4):
        repo.save_suite_run(SuiteRun(agent="a", id=f"r{i}", created_at=float(i)))
    repo.set_baseline("main", "r0", "note")
    assert repo.get_baseline("main").id == "r0"
    assert repo.list_baselines()[0]["note"] == "note"
    assert repo.prune(keep=1) == 2  # r1, r2 go; r3 (newest) and r0 (baseline) stay
    assert {s.id for s in repo.list_suite_runs()} == {"r0", "r3"}
    with pytest.raises(NotFoundError):
        repo.get_baseline("missing")
    with pytest.raises(ValueError):
        repo.prune(-1)


def test_replays_saved_and_listed(repo):
    rid = repo.save_replay("run-1", {"outcome": "fixed", "scenario_name": "s"})
    (item,) = repo.list_replays("run-1")
    assert item["id"] == rid and item["outcome"] == "fixed"
    assert repo.list_replays("other") == []


def test_secrets_are_redacted_on_persist_but_not_in_memory(tmp_path, desk_runs):
    run = desk_runs("resilient")
    run.results[0].trajectory.add_step(
        __import__("agentguard.core.trajectory", fromlist=["StepType"]).StepType.ERROR,
        "auth failed: Authorization: Bearer abcdefghijklmnopqrstuvwxyz and sk-ant-abcdefghijklmnop1234",
    )
    repo = SQLiteRunRepository(tmp_path / "r.db")
    repo.save_suite_run(run)
    raw = sqlite3.connect(tmp_path / "r.db").execute("SELECT payload_json FROM runs").fetchall()
    blob = " ".join(r[0] for r in raw)
    assert "abcdefghijklmnopqrstuvwxyz" not in blob and "sk-ant-abcdefghijklmnop1234" not in blob
    assert "[REDACTED]" in blob
    assert "sk-ant-abcdefghijklmnop1234" in str(run.results[0].trajectory.steps[-1].content)


def test_redact_helper():
    out = redact({"password": "hunter2hunter2", "n": [{"api_key": "x" * 20}], "ok": "fine"})
    assert (
        out["ok"] == "fine" and "hunter2" not in json.dumps(out) and "x" * 20 not in json.dumps(out)
    )


def test_migrations_are_idempotent(tmp_path):
    p = tmp_path / "m.db"
    assert SQLiteRunRepository(p).schema_version == SQLiteRunRepository(p).schema_version == 1

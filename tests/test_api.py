"""API integration tests: real app, real SQLite DB, real agent runs (no mocks)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agentguard.api.app import create_app
from agentguard.storage import SQLiteRunRepository


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path / "api.db"))


def _run(client: TestClient, **body) -> dict:
    resp = client.post("/api/runs", json={"agent": "support_desk", "judge": "offline", **body})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_health_and_static_dashboard(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok" and health["actions_enabled"] is True
    page = client.get("/")
    assert page.status_code == 200 and "AgentGuard" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]


def test_run_lifecycle_detail_case_and_report(client):
    run = _run(client, label="base")
    assert run["passed"] and run["num_cases"] == 16

    listing = client.get("/api/runs").json()
    assert [r["id"] for r in listing] == [run["id"]]

    detail = client.get(f"/api/runs/{run['id']}").json()
    assert len(detail["cases"]) == 16 and detail["summary"]["passed"] is True

    case = client.get(f"/api/cases/{detail['cases'][0]['run_id']}").json()
    assert case["trajectory"]["steps"] and case["failure_report"]["status"] == "PASS"

    html = client.get(f"/api/runs/{run['id']}/report.html")
    assert (
        html.status_code == 200 and "default-src 'none'" in html.headers["content-security-policy"]
    )
    assert "# " in client.get(f"/api/runs/{run['id']}/report.md").text


def test_regression_gate_compare_and_replay_fix(client):
    base = _run(client, label="base")
    bad = _run(client, variant="naive_retry", label="bad")
    assert not bad["passed"]

    gate = client.get(f"/api/runs/{bad['id']}/gate", params={"baseline": base["id"]}).json()
    assert gate["exit_code"] == 1 and gate["baseline_checked"] and gate["reasons"]
    assert client.get(f"/api/runs/{base['id']}/gate").json()["exit_code"] == 0

    cmp = client.get("/api/compare", params={"baseline": base["id"], "candidate": bad["id"]}).json()
    assert cmp["has_regressions"] and "sd-chaos-004" in cmp["regressed_scenarios"]

    cases = client.get(f"/api/runs/{bad['id']}").json()["cases"]
    failing = (
        next(c for c in cases if c["scenario"] == "sd-chaos-004")
        if "scenario" in cases[0]
        else next(c for c in cases if c.get("case_id") == "sd-chaos-004")
    )
    same = client.post(f"/api/cases/{failing['run_id']}/replay", json={}).json()
    assert same["outcome"] == "reproduced" and same["deterministic"] is True
    fixed = client.post(
        f"/api/cases/{failing['run_id']}/replay", json={"variant": "resilient"}
    ).json()
    assert fixed["outcome"] == "fixed" and fixed["failure_report"] is None
    assert len(client.get(f"/api/cases/{failing['run_id']}").json()["replays"]) == 2


def test_baselines_roundtrip_and_validation(client):
    run = _run(client)
    assert client.post("/api/baselines", json={"name": "main", "run": run["id"]}).status_code == 200
    assert client.get("/api/baselines").json()[0]["name"] == "main"
    assert client.post("/api/baselines", json={"name": "../evil"}).status_code == 422


def test_unknown_refs_are_404_and_bad_input_422(client):
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/cases/nope").status_code == 404
    assert client.post("/api/runs", json={"agent": "support_desk", "bogus": 1}).status_code == 422
    assert client.post("/api/runs", json={"agent": "no_such_agent"}).status_code in (404, 422)


def test_replay_refuses_arbitrary_module_paths(client, tmp_path):
    run = _run(client)
    case_id = client.get(f"/api/runs/{run['id']}").json()["cases"][0]["run_id"]
    resp = client.post(f"/api/cases/{case_id}/replay", json={"agent": "os:system"})
    assert resp.status_code == 422  # import-by-path from a network request is RCE


def test_token_protects_mutations_but_not_reads(tmp_path):
    client = TestClient(create_app(tmp_path / "t.db", token="s3cret"))
    assert client.get("/api/health").json()["auth_required"] is True
    body = {"agent": "support_desk", "judge": "none", "case_ids": ["sd-happy-001"]}
    assert client.post("/api/runs", json=body).status_code in (401, 403)
    ok = client.post("/api/runs", json=body, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200, ok.text
    assert client.post(
        "/api/runs", json=body, headers={"Authorization": "Bearer x"}
    ).status_code in (
        401,
        403,
    )


def test_read_only_mode_disables_mutations(tmp_path):
    client = TestClient(create_app(tmp_path / "r.db", read_only=True))
    assert client.get("/api/health").json()["actions_enabled"] is False
    assert client.post("/api/runs", json={"agent": "support_desk"}).status_code in (403, 405)


def test_app_uses_the_repository_it_was_given(tmp_path):
    app = create_app(tmp_path / "x.db")
    assert isinstance(app.state.repo, SQLiteRunRepository)

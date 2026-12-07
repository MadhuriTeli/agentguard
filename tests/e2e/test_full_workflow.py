"""End-to-end: the whole reliability workflow, driven only through the public CLI.

Define agent -> contract -> execute -> trajectory -> evaluate -> chaos -> recovery ->
replay -> regression -> report -> CI quality gate. No mocks, no network, no API keys.
"""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from agentguard.cli import app

runner = CliRunner()


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "e2e.db")


def invoke(*args: str, expect: int = 0):
    result = runner.invoke(app, [str(a) for a in args])
    assert result.exit_code == expect, f"exit {result.exit_code} != {expect}\n{result.output}"
    return result


def test_validate_targets_and_chaos_profiles():
    assert "support_desk" in invoke("targets").output
    assert "flaky_tools" in invoke("chaos-profiles").output
    invoke("validate", "--agent", "support_desk")


def test_run_pass_then_regression_detected_then_replay_proves_fix(db, tmp_path):
    # Execute + evaluate the healthy agent; persist it as the baseline.
    base_json = tmp_path / "base.json"
    invoke(
        "run",
        "-a",
        "support_desk",
        "--judge",
        "offline",
        "--label",
        "base",
        "--db",
        db,
        "--out",
        base_json,
    )
    assert json.loads(base_json.read_text())["summary"]["passed"] is True
    invoke("baseline", "set", "main", "latest", "--db", db)

    # A regressed build: run exits 1 (cases fail), compare exits 1 (regressions).
    invoke(
        "run",
        "-a",
        "support_desk",
        "--variant",
        "naive_retry",
        "--judge",
        "offline",
        "--db",
        db,
        expect=1,
    )
    cmp = invoke("compare", "baseline:main", "latest", "--db", db, "--json", expect=1)
    analysis = json.loads(cmp.output)
    assert analysis["has_regressions"] and "sd-chaos-004" in analysis["regressed_scenarios"]
    assert any(f["severity"] == "critical" for f in analysis["new_failures"])
    invoke("compare", "baseline:main", "latest", "--db", db, "--no-fail")

    # Replay the failing lost-response refund: same faults, patched agent.
    shown = invoke("runs", "show", "latest", "--db", db).output
    assert "sd-chaos-004" in shown
    from agentguard.storage import SQLiteRunRepository

    stored = SQLiteRunRepository(db).get_suite_run("latest").result_for("sd-chaos-004")
    tid = stored.trajectory.id
    # exit 1 = the failure still reproduces (usable as a script/CI signal)
    assert "reproduced" in invoke("replay", tid, "--db", db, expect=1).output.lower()
    assert "fixed" in invoke("replay", tid, "--variant", "resilient", "--db", db).output.lower()


def test_ci_gate_blocks_regression_and_opens_after_fix(db, tmp_path):
    baseline = tmp_path / "baseline.json"
    # First run on a fresh repo: no baseline yet -> gate runs without regression checks.
    invoke("ci", "--baseline-file", baseline, "--update-baseline", "--db", db)
    assert baseline.exists()

    summary = tmp_path / "summary.md"
    invoke(
        "ci",
        "--variant",
        "naive_retry",
        "--baseline-file",
        baseline,
        "--db",
        db,
        "--report-dir",
        tmp_path / "reports",
        "--summary-file",
        summary,
        expect=1,
    )
    assert (tmp_path / "reports" / "report.html").exists()
    assert "regress" in summary.read_text().lower()

    invoke("ci", "--baseline-file", baseline, "--db", db)  # the fix: exit 0


def test_ci_misconfiguration_exits_2(db, tmp_path):
    invoke("ci", "--agent", "does-not-exist", "--db", db, expect=2)
    invoke(
        "ci",
        "--require-baseline",
        "--baseline-file",
        tmp_path / "missing.json",
        "--db",
        db,
        expect=2,
    )


def test_extra_chaos_profile_is_survived_and_overbudget_chaos_is_caught(db):
    # sd-happy-002 has no tight call budget: the agent rides out two 503s per tool.
    invoke(
        "run",
        "-a",
        "support_desk",
        "--case",
        "sd-happy-002",
        "--chaos",
        "flaky_tools",
        "--seed",
        "3",
        "--db",
        db,
    )
    # Blanket chaos also breaks cases whose contracts cap lookups at one call: the
    # contract, not luck, decides — so the run must fail.
    invoke("run", "-a", "support_desk", "--chaos", "flaky_tools", "--db", db, expect=1)


def test_report_formats(db, tmp_path):
    invoke("run", "-a", "support_desk", "--judge", "offline", "--db", db)
    out = tmp_path / "r.html"
    invoke("report", "latest", "-f", "html", "--out", out, "--db", db)
    assert "<html" in out.read_text().lower()
    assert json.loads(invoke("report", "latest", "-f", "json", "--db", db).output)
    assert invoke("report", "latest", "--db", db).output.strip()


def test_demo_command_holds_every_check(tmp_path):
    result = invoke("demo", "--out", tmp_path / "demo")
    assert "DEMO OK" in result.output
    assert (tmp_path / "demo" / "report.html").exists()


def test_bring_your_own_agent_tutorial_run_replay_and_gate(db, tmp_path, monkeypatch):
    """The docs' tutorial path: a plain ``module:Class`` agent, no registration needed."""
    from pathlib import Path

    from agentguard.storage import SQLiteRunRepository

    examples = Path(__file__).resolve().parents[2] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    suite = examples / "my_agent" / "suite.json"
    agent = ("-a", "my_agent.agent:OrderBot", "--tools", "my_agent.tools:TOOLS")

    invoke("validate", suite)
    invoke("run", *agent, suite, "--judge", "offline", "--db", db)  # healthy: exit 0
    invoke("run", *agent, suite, "--agent-opt", "max_retries=0", "--db", db, expect=1)

    stored = SQLiteRunRepository(db).get_suite_run("latest").result_for("ob-002")
    assert stored.meta["tools_path"] == "my_agent.tools:TOOLS"  # recorded for replay
    tid = stored.trajectory.id
    assert (
        "reproduced"
        in invoke(
            "replay", tid, "--agent-opt", "max_retries=0", "--db", db, expect=1
        ).output.lower()
    )
    assert (
        "fixed" in invoke("replay", tid, "--agent-opt", "max_retries=1", "--db", db).output.lower()
    )

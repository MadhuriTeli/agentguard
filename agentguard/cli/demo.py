"""``agentguard demo`` — the whole reliability workflow, end to end, with no API keys.

    Define agent -> Create contract -> Execute -> Capture trajectory -> Evaluate ->
    Inject chaos -> Validate recovery -> Replay -> Detect regression ->
    Generate report -> Enforce CI quality gate

Every step *asserts* the outcome it demonstrates (a baseline that passes, a regressed
build that is caught, a replay that reproduces the failure and then proves the fix ...)
and the command exits non-zero if any of them does not hold, so the demo doubles as a
smoke test of the installed product.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import typer
from rich.panel import Panel
from rich.table import Table

from agentguard.cli._app import app
from agentguard.cli._common import console, results_table
from agentguard.core.harness import HarnessResult
from agentguard.evaluation import RunOptions, get_target, load_suites, replay_stored_run
from agentguard.evaluation.service import resolve_suites_path, run_agent_suites
from agentguard.evaluation.suite_run import SuiteRun
from agentguard.regression.detector import RegressionAnalysis, RegressionDetector
from agentguard.regression.gate import QualityGate, QualityGateConfig, QualityGateResult
from agentguard.reporting import build_report, render_html, render_markdown
from agentguard.reporting.model import case_row
from agentguard.storage import SQLiteRunRepository

_T = TypeVar("_T")

TARGET = "support_desk"
SHOWCASE_CASE = "sd-chaos-004"  # refund executes, response lost to a timeout
BAD_VARIANTS = ("no_retry", "naive_retry", "skip_verification", "overreach")
DEEP_DIVE_VARIANT = "naive_retry"
GOOD_VARIANT = "resilient"


@dataclass
class _Checklist:
    items: list[tuple[str, bool, str]] = field(default_factory=list)

    def add(self, label: str, ok: bool, detail: str = "") -> bool:
        self.items.append((label, ok, detail))
        icon = "[green]✔[/green]" if ok else "[red]✘[/red]"
        console.print(f"  {icon} {label}" + (f" [dim]— {detail}[/dim]" if detail else ""))
        return ok

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.items)


def _step(number: int, title: str) -> None:
    console.rule(f"[bold cyan]Step {number}/11 · {title}")


def _suite(variant: str, label: str, repo: SQLiteRunRepository) -> SuiteRun:
    run = run_agent_suites(
        TARGET, RunOptions(judge="offline", agent_options={"variant": variant}, label=label)
    )
    repo.save_suite_run(run)
    return run


def _require(value: _T | None, what: str) -> _T:
    """Narrow ``Optional`` with a real check (``assert`` is stripped under ``python -O``)."""
    if value is None:
        raise RuntimeError(f"demo invariant violated: missing {what}")
    return value


def _gate(run: SuiteRun, analysis: RegressionAnalysis | None) -> QualityGateResult:
    return QualityGate().evaluate(
        run.results,
        num_regressions=analysis.num_regressions if analysis else 0,
        config=QualityGateConfig(),
    )


def _trajectory_excerpt(result: HarnessResult) -> Table:
    table = Table(title=f"Trajectory of {result.trajectory.scenario_name}", show_lines=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Step")
    table.add_column("Content", overflow="fold")
    colors = {"fault_injected": "yellow", "error": "red", "tool_call": "cyan"}
    for index, step in enumerate(result.trajectory.steps):
        kind = step.type.value
        content = json.dumps(step.to_dict()["content"])
        if step.type.value == "fault_injected":
            fault = step.content
            content = (
                f"{fault.get('fault')} on {fault.get('tool')} -> {json.dumps(fault.get('mutated'))}"
            )
        table.add_row(str(index), f"[{colors.get(kind, 'white')}]{kind}[/]", content[:140])
    return table


def _bad_variant_table(rows: list[tuple[str, SuiteRun, QualityGateResult]]) -> Table:
    table = Table(title="Candidate builds vs. the quality gate")
    table.add_column("Agent variant")
    table.add_column("Passed", justify="right")
    table.add_column("Distinct failure types")
    table.add_column("Gate")
    for variant, run, gate in rows:
        failures = sorted({t for r in run.results for t in case_row(r)["failure_types"]})
        table.add_row(
            variant,
            f"{run.num_passed}/{len(run.results)}",
            ", ".join(failures) or "-",
            "[green]PASS[/green]" if gate.passed else "[red]FAIL[/red]",
        )
    return table


@app.command()
def demo(
    out: Path | None = typer.Option(
        None, help="Directory for the demo database and reports (default: a temp dir)."
    ),
    serve: bool = typer.Option(False, "--serve", help="Open the dashboard on the demo data after."),
    port: int = typer.Option(8000, help="Dashboard port for --serve."),
) -> None:
    """Run the full reliability workflow on the bundled customer-support agent."""
    out_dir = out or Path(tempfile.mkdtemp(prefix="agentguard-demo-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    repo = SQLiteRunRepository(out_dir / "agentguard.db")
    checks = _Checklist()

    console.print(
        Panel.fit(
            "[bold]AgentGuard demo[/bold] — customer-support agent, deterministic and offline\n"
            f"Artifacts: {out_dir}",
            border_style="cyan",
        )
    )

    # 1 ─ Define agent ---------------------------------------------------------------
    _step(1, "Define the agent")
    target = get_target(TARGET)
    console.print(f"Target [bold]{target.name}[/bold]: {target.description}")
    console.print(
        f"  destructive tools: {sorted(target.destructive_tools)}\n"
        f"  state-check tools: {sorted(target.verification_tools)}\n"
        f"  variants under test: {', '.join(target.variants)}"
    )
    checks.add("agent target registered", True, target.name)

    # 2 ─ Create contract ------------------------------------------------------------
    _step(2, "Create the behavioural contracts")
    suites = load_suites(resolve_suites_path(target, None))
    cases = [c for s in suites for c in s.cases]
    for case in cases:
        if case.chaos is not None:
            case.chaos.build()  # validates fault types and parameters
    refund_case = next(c for c in cases if c.id == SHOWCASE_CASE)
    refund_contract = _require(refund_case.contract, f"contract of {SHOWCASE_CASE}")
    console.print_json(json.dumps(refund_contract.model_dump(mode="json", exclude_defaults=True)))
    checks.add(
        "suites and contracts validate",
        True,
        f"{len(suites)} suites, {len(cases)} cases, {sum(1 for c in cases if c.chaos)} with chaos",
    )

    # 3-6 ─ Execute, capture, evaluate, inject chaos, validate recovery --------------------
    _step(3, "Execute scenarios and capture trajectories")
    baseline = _suite(GOOD_VARIANT, "main", repo)
    console.print(results_table(baseline, title=f"Baseline run {baseline.id} (resilient agent)"))
    checks.add(
        "every trajectory captured and persisted",
        len(baseline.results) == len(cases) and repo.get_suite_run(baseline.id).id == baseline.id,
        f"{len(baseline.results)} runs in SQLite",
    )
    showcase = baseline.result_for(SHOWCASE_CASE)
    showcase = _require(showcase, f"baseline result for {SHOWCASE_CASE}")
    console.print(_trajectory_excerpt(showcase))

    _step(4, "Evaluate: contracts, deterministic judges and an offline LLM judge")
    evals = Table(title=f"Evaluator verdicts for {SHOWCASE_CASE}")
    evals.add_column("Evaluator")
    evals.add_column("Verdict")
    evals.add_column("Reason", overflow="fold")
    for result in showcase.all_results:
        evals.add_row(
            result.name,
            "[green]pass[/green]" if result.passed else f"[red]{result.verdict.value}[/red]",
            result.reason[:100],
        )
    console.print(evals)
    checks.add(
        "baseline passes every evaluator",
        baseline.passed,
        f"{baseline.num_passed}/{len(baseline.results)} cases, "
        f"{len({r.name for x in baseline.results for r in x.all_results})} evaluator types",
    )

    _step(5, "Inject chaos")
    chaos_rows = [r for r in baseline.results if r.metrics.num_faults_injected > 0]
    chaos = Table(title="Chaos cases (faults injected into tool results)")
    for column in ("Case", "Faults", "Tool calls", "Outcome"):
        chaos.add_column(column)
    for r in chaos_rows:
        chaos.add_row(
            r.trajectory.scenario_name,
            str(r.metrics.num_faults_injected),
            str(r.metrics.num_tool_calls),
            "[green]recovered[/green]" if r.passed else "[red]failed[/red]",
        )
    console.print(chaos)
    checks.add(
        "faults were injected",
        sum(r.metrics.num_faults_injected for r in chaos_rows) > 0,
        f"{sum(r.metrics.num_faults_injected for r in chaos_rows)} faults in {len(chaos_rows)} cases",
    )

    _step(6, "Validate recovery")
    recovered = sum(1 for r in chaos_rows if r.passed)
    checks.add(
        "agent recovered from every injected fault class",
        bool(chaos_rows) and recovered == len(chaos_rows),
        f"{recovered}/{len(chaos_rows)} (retry, backoff, verify-before-retry, graceful degradation)",
    )
    ledger_safe = showcase.metrics.tool_call_counts.get("issue_refund") == 1
    checks.add(
        "lost-response refund was NOT repeated",
        ledger_safe,
        "issue_refund called once; agent checked get_refund_status instead",
    )

    # baseline pin ------------------------------------------------------------------
    repo.set_baseline("main", baseline.id, note="demo baseline (resilient agent)")
    baseline_file = out_dir / "baseline.json"
    baseline_file.write_text(json.dumps(baseline.to_dict(), indent=2))

    # 7 ─ Replay -----------------------------------------------------------------------
    _step(7, "Replay a production failure")
    console.print(
        "A regressed build ships. We'll compare several candidates against the baseline,"
        f" then replay the failing `{SHOWCASE_CASE}` run."
    )
    candidates: list[tuple[str, SuiteRun, QualityGateResult]] = []
    analyses: dict[str, RegressionAnalysis] = {}
    for variant in BAD_VARIANTS:
        run = _suite(variant, f"candidate:{variant}", repo)
        analysis = RegressionDetector().analyze(baseline, run)
        analyses[variant] = analysis
        candidates.append((variant, run, _gate(run, analysis)))
    console.print(_bad_variant_table(candidates))

    bad = next(run for variant, run, _ in candidates if variant == DEEP_DIVE_VARIANT)
    failing = bad.result_for(SHOWCASE_CASE)
    failing = _require(failing, f"candidate result for {SHOWCASE_CASE}")
    console.print(failing.failure_report().render())
    target_obj = get_target(TARGET)
    unchanged = replay_stored_run(failing, target_obj, agent_options={"variant": DEEP_DIVE_VARIANT})
    patched = replay_stored_run(failing, target_obj, agent_options={"variant": GOOD_VARIANT})
    repo.save_replay(failing.trajectory.id, unchanged.as_dict())
    repo.save_replay(
        failing.trajectory.id, {**patched.as_dict(), "agent_options": {"variant": GOOD_VARIANT}}
    )
    checks.add(
        "replaying the unchanged agent reproduces the failure deterministically",
        unchanged.outcome == "reproduced" and unchanged.deterministic,
        f"outcome={unchanged.outcome}, divergences={len(unchanged.divergences)}",
    )
    checks.add(
        "replaying the patched agent against the same faults proves the fix",
        patched.outcome == "fixed",
        f"outcome={patched.outcome} ({len(patched.divergences)} divergent steps vs. the original)",
    )

    # 8 ─ Regression detection --------------------------------------------------------------
    _step(8, "Detect regressions against the baseline")
    analysis = analyses[DEEP_DIVE_VARIANT]
    reg = Table(title=f"{DEEP_DIVE_VARIANT} vs baseline")
    for column in ("Scenario", "Check", "Change"):
        reg.add_column(column)
    for entry in analysis.regressions[:12]:
        reg.add_row(
            entry.scenario_name,
            entry.eval_name,
            f"[green]{entry.baseline_verdict}[/green] → [red]{entry.candidate_verdict}[/red]",
        )
    console.print(reg)
    console.print(
        f"{len(analysis.regressed_scenarios)} scenario(s) regressed; "
        f"{len(analysis.new_failures)} new failure type(s); "
        f"{len(analysis.metric_regressions)} aggregate metric(s) regressed."
    )
    checks.add("regression detector flags the bad build", analysis.has_regressions)
    checks.add(
        "every flawed variant is detected",
        all(analyses[v].has_regressions for v in BAD_VARIANTS),
        ", ".join(BAD_VARIANTS),
    )

    # 9 ─ Report -----------------------------------------------------------------------------
    _step(9, "Generate the report")
    gate_bad = _gate(bad, analysis)
    report = build_report(
        bad,
        baseline=baseline,
        analysis=analysis,
        gate=gate_bad,
        replays=[unchanged.as_dict(), patched.as_dict()],
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "report.md").write_text(render_markdown(report))
    (out_dir / "report.html").write_text(render_html(report))
    checks.add(
        "report written (json, markdown, self-contained html)",
        all((out_dir / n).stat().st_size > 0 for n in ("report.json", "report.md", "report.html")),
        str(out_dir / "report.html"),
    )

    # 10/11 ─ CI gate: the real `agentguard ci` command, real exit codes -------------------
    def _ci(variant: str | None) -> subprocess.CompletedProcess[str]:
        cmd = [
            sys.executable,
            "-m",
            "agentguard",
            "ci",
            "--agent",
            TARGET,
            "--baseline-file",
            str(baseline_file),
            "--db",
            str(out_dir / "ci.db"),
            "--report-dir",
            str(out_dir / f"ci-{variant or 'fix'}"),
        ]
        if variant:
            cmd += ["--variant", variant]
        return subprocess.run(cmd, capture_output=True, text=True, check=False)

    _step(10, "Enforce the CI quality gate on the regressed build")
    gate_bad = _gate(bad, analysis)
    blocked = _ci(DEEP_DIVE_VARIANT)
    console.print(
        f"[dim]$ agentguard ci --agent {TARGET} --variant {DEEP_DIVE_VARIANT} "
        f"--baseline-file baseline.json   -> exit code {blocked.returncode}[/dim]"
    )
    for reason in gate_bad.reasons:
        console.print(f"  [red]- {reason}[/red]")
    checks.add(
        "`agentguard ci` exits 1 on the regressed build (merge blocked)",
        blocked.returncode == 1
        and not gate_bad.passed
        and "QUALITY GATE: FAILED" in blocked.stdout,
        f"exit code {blocked.returncode}, {len(gate_bad.reasons)} gate reasons",
    )

    _step(11, "Ship the fix — the gate opens")
    fixed = _suite(GOOD_VARIANT, "candidate:fix", repo)
    fixed_analysis = RegressionDetector().analyze(baseline, fixed)
    gate_good = _gate(fixed, fixed_analysis)
    opened = _ci(None)
    console.print(
        f"[dim]$ agentguard ci --agent {TARGET} --baseline-file baseline.json"
        f"   -> exit code {opened.returncode}[/dim]"
    )
    checks.add(
        "`agentguard ci` exits 0 on the fixed build, with zero regressions",
        opened.returncode == 0
        and gate_good.passed
        and not fixed_analysis.has_regressions
        and "QUALITY GATE: PASSED" in opened.stdout,
        f"exit code {opened.returncode}, {fixed.num_passed}/{len(fixed.results)} cases",
    )

    # summary ---------------------------------------------------------------------------------
    console.rule("[bold]Result")
    verdict = (
        "[bold green]DEMO OK[/bold green]" if checks.ok else "[bold red]DEMO FAILED[/bold red]"
    )
    passed = sum(1 for _, ok, _ in checks.items if ok)
    console.print(f"{verdict} — {passed}/{len(checks.items)} checks held")
    console.print(f"Browse it:  agentguard serve --db {out_dir / 'agentguard.db'}")

    if serve:
        import uvicorn

        from agentguard.api import create_app

        console.print(f"Dashboard: http://127.0.0.1:{port}/")
        uvicorn.run(create_app(out_dir / "agentguard.db"), host="127.0.0.1", port=port)
    if not checks.ok:
        raise typer.Exit(code=1)

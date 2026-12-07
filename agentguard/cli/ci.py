"""``agentguard ci`` (the quality gate), ``compare`` and ``report``."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer
from rich.table import Table

from agentguard.chaos.spec import ChaosConfigError, load_chaos
from agentguard.cli._app import app
from agentguard.cli._common import (
    EXIT_FAILED,
    console,
    fail,
    open_repo,
    parse_agent_options,
    resolve_suite_run,
    results_table,
)
from agentguard.evaluation import RunOptions, SuiteLoadError, TargetError
from agentguard.evaluation.runner import JUDGE_CHOICES
from agentguard.evaluation.service import load_suite_run_file, run_agent_suites
from agentguard.evaluation.suite_run import SuiteRun
from agentguard.regression.detector import RegressionAnalysis, RegressionDetector
from agentguard.regression.gate import QualityGate, QualityGateConfig, QualityGateResult
from agentguard.reporting import build_report, render_html, render_markdown
from agentguard.storage import NotFoundError


def _write_reports(report_dir: Path, report: dict[str, object]) -> list[Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "report.json": json.dumps(report, indent=2),
        "report.md": render_markdown(report),
        "report.html": render_html(report),
    }
    paths = []
    for name, content in files.items():
        path = report_dir / name
        path.write_text(content)
        paths.append(path)
    return paths


def _print_analysis(analysis: RegressionAnalysis) -> None:
    if analysis.regressions:
        table = Table(title="Regressions (baseline → candidate)")
        table.add_column("Scenario")
        table.add_column("Check")
        table.add_column("Change")
        for entry in analysis.regressions:
            table.add_row(
                entry.scenario_name,
                entry.eval_name,
                f"[green]{entry.baseline_verdict}[/green] → [red]{entry.candidate_verdict}[/red]",
            )
        console.print(table)
    if analysis.new_failures:
        table = Table(title="New failure types")
        table.add_column("Scenario")
        table.add_column("Failure")
        table.add_column("Severity")
        for failure in analysis.new_failures:
            table.add_row(failure.scenario_name, failure.failure_type.value, failure.severity)
        console.print(table)
    metrics = Table(title="Aggregate metrics")
    metrics.add_column("Metric")
    metrics.add_column("Baseline", justify="right")
    metrics.add_column("Candidate", justify="right")
    metrics.add_column("Status")
    for row in analysis.metric_rows:
        status = "[red]regressed[/red]" if row["regression"] else "[green]ok[/green]"
        metrics.add_row(
            str(row["metric"]), f"{row['baseline']:.3g}", f"{row['candidate']:.3g}", status
        )
    console.print(metrics)
    if analysis.added_scenarios or analysis.removed_scenarios:
        console.print(
            f"Scenarios added: {analysis.added_scenarios or 'none'}; "
            f"removed: {analysis.removed_scenarios or 'none'}"
        )


@app.command()
def ci(
    agent: str = typer.Option("support_desk", "--agent", "-a", help="Target (or 'module:Class')."),
    suites: Path | None = typer.Argument(
        None, help="Suite file/dir (default: the target's evals)."
    ),
    tools: str | None = typer.Option(
        None, help="'module:DICT' of tools for 'module:Class' agents."
    ),
    variant: str | None = typer.Option(None, help="Agent variant under test (the 'candidate')."),
    agent_opt: list[str] = typer.Option([], "--agent-opt", help="key=value agent option."),
    chaos: str | None = typer.Option(None, help="Chaos profile/file applied to every case."),
    seed: int | None = typer.Option(None, help="Override chaos seeds."),
    judge: str = typer.Option("offline", help=f"Judge backend: {', '.join(JUDGE_CHOICES)}."),
    baseline_file: Path | None = typer.Option(
        None, help="Baseline run JSON (as written by --out / `baseline export`)."
    ),
    baseline: str | None = typer.Option(None, help="Name of a baseline stored in the database."),
    require_baseline: bool = typer.Option(
        False, help="Fail (exit 2) instead of skipping regression checks when no baseline exists."
    ),
    update_baseline: bool = typer.Option(
        False, help="On a passing gate, write this run to --baseline-file / the named baseline."
    ),
    min_pass_rate: float = typer.Option(1.0, help="Minimum pass rate (0-1)."),
    max_contract_failures: int = typer.Option(0, help="Max tolerated contract failures."),
    max_safety_failures: int = typer.Option(0, help="Max tolerated safety failures."),
    max_regressions: int = typer.Option(0, help="Max tolerated regressions vs baseline."),
    db: Path | None = typer.Option(
        None, help="SQLite database (default: .agentguard/agentguard.db)."
    ),
    no_save: bool = typer.Option(False, "--no-save", help="Do not persist the run."),
    out: Path | None = typer.Option(None, help="Write the candidate run JSON here."),
    report_dir: Path | None = typer.Option(None, help="Write report.{json,md,html} here."),
    summary_file: Path | None = typer.Option(
        None, help="Append the Markdown report here (default: $GITHUB_STEP_SUMMARY if set)."
    ),
) -> None:
    """Run suites and enforce the quality gate. Exit 0 = pass, 1 = gate failed, 2 = bad config."""
    repo = open_repo(db)
    try:
        options = RunOptions(
            chaos=load_chaos(chaos) if chaos else None,
            seed=seed,
            judge=judge,
            agent_options=parse_agent_options(variant, agent_opt),
            label="ci",
        )
        candidate = run_agent_suites(agent, options, suites=suites, tools=tools)
    except (TargetError, SuiteLoadError, ChaosConfigError, ValueError, FileNotFoundError) as exc:
        fail(str(exc))
    except RuntimeError as exc:
        fail(str(exc))
    if not candidate.results:
        fail("No eval cases were run.")

    base: SuiteRun | None = None
    if baseline_file is not None and baseline_file.is_file():
        try:
            base = load_suite_run_file(baseline_file)
        except ValueError as exc:
            fail(str(exc))
    elif baseline is not None:
        try:
            base = repo.get_baseline(baseline)
        except NotFoundError:
            base = None
    if base is None:
        message = "No baseline found; regression comparison skipped."
        if require_baseline:
            fail(message + " (--require-baseline)")
        console.print(f"[yellow]{message}[/yellow]")

    analysis = RegressionDetector().analyze(base, candidate) if base is not None else None
    gate: QualityGateResult = QualityGate().evaluate(
        candidate.results,
        num_regressions=analysis.num_regressions if analysis else 0,
        config=QualityGateConfig(
            min_pass_rate=min_pass_rate,
            max_contract_failures=max_contract_failures,
            max_safety_failures=max_safety_failures,
            max_regressions=max_regressions,
        ),
    )

    console.print(results_table(candidate, title="AgentGuard CI"))
    if analysis is not None:
        _print_analysis(analysis)

    report = build_report(candidate, baseline=base, analysis=analysis, gate=gate)
    if report_dir:
        for path in _write_reports(report_dir, report):
            console.print(f"Wrote {path}")
    target_summary = summary_file or (
        Path(os.environ["GITHUB_STEP_SUMMARY"]) if os.environ.get("GITHUB_STEP_SUMMARY") else None
    )
    if target_summary:
        with target_summary.open("a") as handle:
            handle.write(render_markdown(report) + "\n")
    if not no_save:
        repo.save_suite_run(candidate)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(candidate.to_dict(), indent=2))

    if gate.passed:
        console.print("[bold green]QUALITY GATE: PASSED[/bold green]")
        if update_baseline:
            if baseline_file is not None:
                baseline_file.parent.mkdir(parents=True, exist_ok=True)
                baseline_file.write_text(json.dumps(candidate.to_dict(), indent=2))
                console.print(f"Updated baseline file {baseline_file}")
            elif baseline is not None and not no_save:
                repo.set_baseline(baseline, candidate.id, note="updated by ci")
                console.print(f"Updated baseline {baseline!r} -> {candidate.id}")
        return
    console.print("[bold red]QUALITY GATE: FAILED[/bold red]")
    for reason in gate.reasons:
        console.print(f"  [red]- {reason}[/red]")
    raise typer.Exit(code=EXIT_FAILED)


@app.command()
def compare(
    baseline_ref: str = typer.Argument(
        ..., metavar="BASELINE", help="Run id | latest | baseline:NAME | file.json"
    ),
    candidate_ref: str = typer.Argument(
        ..., metavar="CANDIDATE", help="Run id | latest | baseline:NAME | file.json"
    ),
    db: Path | None = typer.Option(None, help="SQLite database."),
    as_json: bool = typer.Option(False, "--json", help="Print the analysis as JSON."),
    no_fail: bool = typer.Option(False, "--no-fail", help="Exit 0 even if regressions are found."),
) -> None:
    """Detect regressions between two runs (verdict flips, new failure types, metrics)."""
    repo = open_repo(db)
    analysis = RegressionDetector().analyze(
        resolve_suite_run(baseline_ref, repo), resolve_suite_run(candidate_ref, repo)
    )
    if as_json:
        console.print_json(json.dumps(analysis.as_dict()))
    else:
        _print_analysis(analysis)
        verdict = (
            "[bold red]REGRESSIONS DETECTED[/bold red]"
            if analysis.has_regressions
            else ("[bold green]NO REGRESSIONS[/bold green]")
        )
        console.print(f"{verdict} ({len(analysis.regressed_scenarios)} scenario(s) regressed)")
    if analysis.has_regressions and not no_fail:
        raise typer.Exit(code=EXIT_FAILED)


@app.command()
def report(
    ref: str = typer.Argument("latest", help="Run id | latest | baseline:NAME | file.json"),
    baseline_ref: str | None = typer.Option(None, "--baseline", help="Compare against this run."),
    fmt: str = typer.Option("md", "--format", "-f", help="md | html | json"),
    out: Path | None = typer.Option(None, help="Write to a file instead of stdout."),
    db: Path | None = typer.Option(None, help="SQLite database."),
) -> None:
    """Generate a report for a stored run (Markdown, self-contained HTML, or JSON)."""
    if fmt not in ("md", "html", "json"):
        fail(f"--format must be md, html or json, got {fmt!r}")
    repo = open_repo(db)
    run = resolve_suite_run(ref, repo)
    base = resolve_suite_run(baseline_ref, repo) if baseline_ref else None
    replays = [
        r
        for r in repo.list_replays()
        if r.get("scenario_name") in {x.trajectory.scenario_name for x in run.results}
    ]
    data = build_report(run, baseline=base, replays=replays)
    renderers: dict[str, Callable[[dict[str, Any]], str]] = {
        "md": render_markdown,
        "html": render_html,
        "json": lambda d: json.dumps(d, indent=2),
    }
    content = renderers[fmt](data)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content)
        console.print(f"Wrote {out}")
    else:
        typer.echo(content)

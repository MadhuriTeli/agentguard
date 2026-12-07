"""``agentguard runs ...``, ``agentguard baseline ...`` and ``agentguard replay``."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from rich.table import Table

from agentguard.cli._app import app as root_app
from agentguard.cli._app import baseline_app, runs_app
from agentguard.cli._common import (
    EXIT_FAILED,
    console,
    fail,
    open_repo,
    parse_agent_options,
    print_trajectory,
    resolve_suite_run,
    results_table,
)
from agentguard.core.replay import Alignment
from agentguard.evaluation import TargetError, get_target, replay_stored_run
from agentguard.storage import NotFoundError


def _ts(value: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(value))


@runs_app.command("list")
def runs_list(
    limit: int = typer.Option(20, help="Max rows."),
    agent: str | None = typer.Option(None, help="Filter by agent/target name."),
    db: Path | None = typer.Option(None, help="SQLite database."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """List recorded suite runs, newest first."""
    rows = open_repo(db).list_suite_runs(limit=limit, agent=agent)
    if as_json:
        console.print_json(json.dumps([r.as_dict() for r in rows]))
        return
    table = Table(title="Suite runs")
    for col in ("Run", "When", "Agent", "Label", "Passed", "Rate"):
        table.add_column(col)
    for r in rows:
        style = "green" if r.passed else "red"
        table.add_row(
            r.id,
            _ts(r.created_at),
            r.agent,
            r.label or "-",
            f"[{style}]{r.num_passed}/{r.num_cases}[/{style}]",
            f"{r.pass_rate:.0%}",
        )
    console.print(table)


@runs_app.command("show")
def runs_show(
    ref: str = typer.Argument("latest", help="Run id | prefix | latest | baseline:NAME"),
    case: str | None = typer.Option(None, help="Show one case: failure report and trajectory."),
    db: Path | None = typer.Option(None, help="SQLite database."),
) -> None:
    """Show a suite run, or drill into one case."""
    repo = open_repo(db)
    run = resolve_suite_run(ref, repo)
    if case is None:
        console.print(results_table(run))
        return
    result = next(
        (r for r in run.results if case in (r.trajectory.scenario_name, r.trajectory.id)), None
    )
    if result is None:
        fail(f"No case {case!r} in run {run.id}")
    console.print(result.failure_report().render())
    print_trajectory(result)


@baseline_app.command("set")
def baseline_set(
    name: str = typer.Argument(..., help="Baseline name, e.g. main"),
    ref: str = typer.Argument("latest", help="Run to promote (id | prefix | latest)."),
    note: str = typer.Option("", help="Free-form note."),
    db: Path | None = typer.Option(None, help="SQLite database."),
) -> None:
    """Promote a run to a named baseline."""
    repo = open_repo(db)
    try:
        repo.set_baseline(name, ref, note)
    except NotFoundError as exc:
        fail(str(exc))
    console.print(f"Baseline [bold]{name}[/bold] -> {repo.get_baseline(name).id}")


@baseline_app.command("list")
def baseline_list(db: Path | None = typer.Option(None, help="SQLite database.")) -> None:
    """List named baselines."""
    table = Table(title="Baselines")
    for col in ("Name", "Run", "Set at", "Note"):
        table.add_column(col)
    for b in open_repo(db).list_baselines():
        table.add_row(b["name"], b["suite_run_id"], _ts(b["set_at"]), b["note"] or "-")
    console.print(table)


@baseline_app.command("export")
def baseline_export(
    ref: str = typer.Argument(..., help="baseline:NAME | run id | latest"),
    path: Path = typer.Argument(..., help="Destination JSON file (commit it as your CI baseline)."),
    db: Path | None = typer.Option(None, help="SQLite database."),
) -> None:
    """Export a run (or baseline) to JSON, for `ci --baseline-file`."""
    run = resolve_suite_run(ref, open_repo(db))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run.to_dict(), indent=2))
    console.print(f"Exported run {run.id} -> {path}")


@root_app.command()
def replay(
    run_id: str = typer.Argument(..., help="Trajectory id (or prefix) of a stored case run."),
    agent: str | None = typer.Option(
        None, "--agent", "-a", help="Target (default: the original's)."
    ),
    tools: str | None = typer.Option(
        None, "--tools", help="'module:DICT' of tools (default: the original run's)."
    ),
    variant: str | None = typer.Option(None, help="Patched agent variant to replay against."),
    agent_opt: list[str] = typer.Option(
        [], "--agent-opt", help="key=value overrides (repeatable)."
    ),
    alignment: str = typer.Option("tool", help="Fault alignment: tool | execution."),
    judge: str | None = typer.Option(None, help="Judge backend (default: as the original)."),
    save: bool = typer.Option(True, help="Persist the replay result."),
    db: Path | None = typer.Option(None, help="SQLite database."),
) -> None:
    """Deterministically replay a stored run (same input, same faults) against an agent.

    With no overrides the original agent should reproduce the failure step for step;
    with --variant / --agent-opt you verify that a fix resolves it.
    """
    if alignment not in ("tool", "execution"):
        fail("--alignment must be 'tool' or 'execution'")
    repo = open_repo(db)
    try:
        stored = repo.get_run(run_id).result
        target = get_target(
            agent or str(stored.meta.get("target") or ""),
            tools or stored.meta.get("tools_path"),
        )
        result = replay_stored_run(
            stored,
            target,
            agent_options=parse_agent_options(variant, agent_opt),
            judge=judge,
            alignment=alignment_cast(alignment),
        )
    except (NotFoundError, TargetError, ValueError) as exc:
        fail(str(exc))

    style = {"fixed": "green", "stable": "green", "reproduced": "yellow", "regressed": "red"}[
        result.outcome
    ]
    console.print(
        f"Replay of [bold]{stored.trajectory.scenario_name}[/bold]: "
        f"[{style}]{result.outcome.upper()}[/{style}] "
        f"(original {'PASS' if result.original_passed else 'FAIL'} → "
        f"replay {'PASS' if result.replayed_passed else 'FAIL'}; "
        f"{len(result.divergences)} divergent step(s))"
    )
    if result.replayed_run is not None and not result.replayed_passed:
        console.print(result.replayed_run.failure_report().render())
    payload = {**result.as_dict(), "agent_options": parse_agent_options(variant, agent_opt)}
    if save:
        replay_id = repo.save_replay(stored.trajectory.id, payload)
        console.print(f"Saved replay {replay_id}")
    if result.outcome in ("reproduced", "regressed"):
        raise typer.Exit(code=EXIT_FAILED)


def alignment_cast(value: str) -> Alignment:
    return "execution" if value == "execution" else "tool"

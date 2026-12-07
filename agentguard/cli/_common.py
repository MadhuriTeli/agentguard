"""Helpers shared by CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NoReturn

import typer
from rich.console import Console
from rich.table import Table

from agentguard.core.harness import HarnessResult
from agentguard.evaluation.service import load_suite_run_file
from agentguard.evaluation.suite_run import SuiteRun
from agentguard.reporting.model import case_row
from agentguard.storage import NotFoundError, SQLiteRunRepository

console = Console()
err_console = Console(stderr=True)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


def fail(message: str, code: int = EXIT_USAGE) -> NoReturn:
    err_console.print(f"[bold red]error:[/bold red] {message}")
    raise typer.Exit(code=code)


def parse_agent_options(variant: str | None, pairs: list[str]) -> dict[str, Any]:
    """``--variant x`` and repeated ``--agent-opt key=value`` (value parsed as JSON if possible)."""
    options: dict[str, Any] = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key:
            fail(f"--agent-opt expects key=value, got {pair!r}")
        try:
            options[key] = json.loads(raw)
        except json.JSONDecodeError:
            options[key] = raw
    if variant:
        options["variant"] = variant
    return options


def open_repo(db: Path | None) -> SQLiteRunRepository:
    return SQLiteRunRepository(db)


def resolve_suite_run(ref: str, repo: SQLiteRunRepository) -> SuiteRun:
    """``latest`` | run id/prefix | ``baseline:NAME`` | path to an exported JSON file."""
    try:
        if ref.startswith("baseline:"):
            return repo.get_baseline(ref.split(":", 1)[1])
        path = Path(ref)
        if path.suffix == ".json" and path.is_file():
            return load_suite_run_file(path)
        return repo.get_suite_run(ref)
    except NotFoundError as exc:
        fail(str(exc))
    except ValueError as exc:
        fail(str(exc))


def verdict_markup(passed: bool) -> str:
    return "[green]PASS[/green]" if passed else "[red]FAIL[/red]"


def results_table(run: SuiteRun, title: str | None = None) -> Table:
    table = Table(title=title or f"{run.agent} · run {run.id}", show_lines=False)
    table.add_column("Case", no_wrap=True)
    table.add_column("Verdict")
    table.add_column("Tools", justify="right")
    table.add_column("Faults", justify="right")
    table.add_column("Denied", justify="right")
    table.add_column("Failures")
    for result in run.results:
        row = case_row(result)
        table.add_row(
            row["case_id"],
            verdict_markup(row["passed"]),
            str(row["tool_calls"]),
            str(row["faults_injected"]),
            str(row["denied_calls"]),
            ", ".join(row["failure_types"]) or "-",
        )
    return table


def print_trajectory(result: HarnessResult) -> None:
    table = Table(title=f"Trajectory {result.trajectory.id}")
    table.add_column("#", justify="right")
    table.add_column("Step")
    table.add_column("Content", overflow="fold")
    for index, step in enumerate(result.trajectory.steps):
        table.add_row(str(index), step.type.value, json.dumps(step.to_dict()["content"])[:300])
    console.print(table)

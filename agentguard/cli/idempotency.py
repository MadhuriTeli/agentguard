"""``agentguard idempotency``: lose each side-effecting response and look for duplicate effects."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.table import Table

from agentguard.cli._app import app
from agentguard.cli._common import EXIT_FAILED, console, fail, parse_agent_options
from agentguard.evaluation import RunOptions, SuiteLoadError, TargetError, get_target, load_suites
from agentguard.evaluation.idempotency import ProbeVerdict, probe_idempotency
from agentguard.evaluation.service import resolve_suites_path


@app.command()
def idempotency(
    suites: Path | None = typer.Argument(
        None, help="Suite file or directory. Defaults to the target's own evals/ directory."
    ),
    agent: str = typer.Option(..., "--agent", "-a", help="Registered target with capabilities."),
    tool: list[str] = typer.Option([], "--tool", help="Only probe this tool (repeatable)."),
    variant: str | None = typer.Option(None, help="Agent variant, for targets that have them."),
    agent_opt: list[str] = typer.Option([], "--agent-opt", help="key=value agent option."),
    tag: list[str] = typer.Option([], help="Only probe cases with this tag (repeatable)."),
    case: list[str] = typer.Option([], help="Only probe this case id (repeatable)."),
    show_all: bool = typer.Option(
        False, "--all", help="Also list probes where the tool never took effect."
    ),
    strict: bool = typer.Option(
        False, "--strict", help="Also fail when a duplicate was only stopped by policy."
    ),
    out: Path | None = typer.Option(None, help="Also write the report as JSON to this file."),
) -> None:
    """Time out every side-effecting call *after* it ran; exit 1 if any operation is applied twice."""
    try:
        target = get_target(agent)
        loaded = load_suites(resolve_suites_path(target, suites))
        report = probe_idempotency(
            target,
            loaded,
            RunOptions(
                agent_options=parse_agent_options(variant, agent_opt), tags=tag, case_ids=case
            ),
            tools=tool or None,
        )
    except (TargetError, SuiteLoadError, FileNotFoundError, ValueError) as exc:
        fail(str(exc))

    table = Table(title=f"Idempotency probe: {report.target}")
    for column in ("Case", "Tool", "Verdict", "Calls", "Effects", "Detail"):
        table.add_column(column)
    colour = {
        ProbeVerdict.SAFE: "green",
        ProbeVerdict.BLOCKED: "yellow",
        ProbeVerdict.DUPLICATE: "red",
        ProbeVerdict.NOT_EXERCISED: "dim",
    }
    for outcome in report.outcomes:
        if outcome.verdict is ProbeVerdict.NOT_EXERCISED and not show_all:
            continue
        c = colour[outcome.verdict]
        table.add_row(
            outcome.case_id,
            outcome.tool,
            f"[{c}]{outcome.verdict.value}[/{c}]",
            str(outcome.calls),
            str(outcome.effects),
            outcome.detail,
        )
    console.print(table)
    console.print(
        f"{len(report.exercised)} exercised · {len(report.duplicates)} duplicate side effect(s) "
        f"· {len(report.blocked)} blocked by policy "
        f"· {len(report.outcomes) - len(report.exercised)} not exercised"
    )
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report.as_dict(), indent=2))
        console.print(f"Wrote {out}")
    if not report.passed or (strict and report.blocked):
        raise typer.Exit(code=EXIT_FAILED)

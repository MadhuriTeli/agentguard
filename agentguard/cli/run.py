"""``agentguard run`` / ``validate`` / ``targets`` / ``chaos-profiles``."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.table import Table

from agentguard.chaos.spec import PROFILES, ChaosConfigError, load_chaos
from agentguard.cli._app import app
from agentguard.cli._common import (
    EXIT_FAILED,
    console,
    fail,
    open_repo,
    parse_agent_options,
    results_table,
)
from agentguard.evaluation import (
    RunOptions,
    SuiteLoadError,
    TargetError,
    get_target,
    list_targets,
    load_suites,
)
from agentguard.evaluation.runner import JUDGE_CHOICES
from agentguard.evaluation.service import resolve_suites_path, run_agent_suites


@app.command()
def run(
    suites: Path | None = typer.Argument(
        None, help="Suite file or directory. Defaults to the target's own evals/ directory."
    ),
    agent: str = typer.Option(
        ...,
        "--agent",
        "-a",
        help="Registered target (see `agentguard targets`) or a 'module:Class' path.",
    ),
    tools: str | None = typer.Option(
        None, help="'module:DICT' of tool callables (only for 'module:Class' agents)."
    ),
    variant: str | None = typer.Option(None, help="Agent variant, for targets that have them."),
    agent_opt: list[str] = typer.Option(
        [], "--agent-opt", help="key=value agent option (repeatable)."
    ),
    chaos: str | None = typer.Option(
        None, help="Chaos profile name or JSON file applied to *every* case (see chaos-profiles)."
    ),
    seed: int | None = typer.Option(None, help="Override every chaos seed."),
    judge: str = typer.Option("none", help=f"LLM-as-a-judge backend: {', '.join(JUDGE_CHOICES)}."),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Simulate side-effecting tools instead of calling them (needs target capabilities).",
    ),
    grant: list[str] = typer.Option(
        [],
        "--grant",
        help="Permission granted to every case, overriding suite/target grants (repeatable).",
    ),
    tag: list[str] = typer.Option([], help="Only run cases with this tag (repeatable)."),
    case: list[str] = typer.Option([], help="Only run this case id (repeatable)."),
    label: str = typer.Option("", help="Free-form label stored with the run."),
    db: Path | None = typer.Option(
        None, help="SQLite database (default: $AGENTGUARD_DB or .agentguard/)."
    ),
    no_save: bool = typer.Option(False, "--no-save", help="Do not persist the run."),
    out: Path | None = typer.Option(None, help="Also write the full run as JSON to this file."),
) -> None:
    """Run eval suites through the harness and report PASS/FAIL (exit 1 if any case fails)."""
    try:
        chaos_spec = load_chaos(chaos) if chaos else None
        options = RunOptions(
            chaos=chaos_spec,
            seed=seed,
            judge=judge,
            agent_options=parse_agent_options(variant, agent_opt),
            label=label,
            tags=tag,
            case_ids=case,
            dry_run=dry_run,
            permissions=grant or None,
        )
        suite_run = run_agent_suites(agent, options, suites=suites, tools=tools)
    except (TargetError, SuiteLoadError, ChaosConfigError, ValueError, FileNotFoundError) as exc:
        fail(str(exc))
    except RuntimeError as exc:
        fail(str(exc))

    if not suite_run.results:
        fail("No cases matched (check --tag / --case filters).")

    console.print(results_table(suite_run))
    summary = suite_run.metrics
    console.print(
        f"{suite_run.num_passed}/{len(suite_run.results)} passed "
        f"({summary.pass_rate:.0%}) · contract failures {summary.contract_failures} · "
        f"safety failures {summary.safety_failures} · run id [bold]{suite_run.id}[/bold]"
    )
    if not no_save:
        repo = open_repo(db)
        repo.save_suite_run(suite_run)
        console.print(f"Saved to {repo.path}")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(suite_run.to_dict(), indent=2))
        console.print(f"Wrote {out}")
    if not suite_run.passed:
        raise typer.Exit(code=EXIT_FAILED)


@app.command()
def validate(
    suites: Path | None = typer.Argument(None, help="Suite file or directory to validate."),
    agent: str = typer.Option(
        "support_desk", "--agent", "-a", help="Target whose default suites to use."
    ),
) -> None:
    """Validate eval suites: schema, contracts, chaos specs and duplicate case ids."""
    try:
        target = get_target(agent)
        path = resolve_suites_path(target, suites)
        loaded = load_suites(path)
        for suite in loaded:
            for item in suite.cases:
                if item.chaos is not None:
                    item.chaos.build()  # raises ChaosConfigError on unknown faults/params
    except (TargetError, SuiteLoadError, ChaosConfigError, FileNotFoundError) as exc:
        fail(str(exc))
    total = sum(len(s.cases) for s in loaded)
    console.print(f"[green]OK[/green] {len(loaded)} suite(s), {total} case(s) valid in {path}")


@app.command()
def targets() -> None:
    """List registered agent targets."""
    table = Table(title="Agent targets")
    table.add_column("Name")
    table.add_column("Description")
    table.add_column("Options")
    for name in list_targets():
        try:
            target = get_target(name)
        except TargetError as exc:
            table.add_row(name, f"[red]{exc}[/red]", "")
            continue
        table.add_row(name, target.description, ", ".join(target.agent_options) or "-")
    console.print(table)


@app.command("chaos-profiles")
def chaos_profiles() -> None:
    """List built-in chaos profiles."""
    table = Table(title="Chaos profiles")
    table.add_column("Profile")
    table.add_column("Description")
    for name, spec in sorted(PROFILES.items()):
        table.add_row(name, spec.description)
    console.print(table)

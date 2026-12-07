"""The Typer application objects (kept separate so command modules can import them)."""

from __future__ import annotations

import typer

app = typer.Typer(
    help="AgentGuard: reliability engineering for AI agents — contracts, chaos, evaluation, "
    "replay and CI quality gates.",
    no_args_is_help=True,
    add_completion=False,
)
runs_app = typer.Typer(help="Browse recorded runs.", no_args_is_help=True)
baseline_app = typer.Typer(help="Manage named baselines.", no_args_is_help=True)
app.add_typer(runs_app, name="runs")
app.add_typer(baseline_app, name="baseline")

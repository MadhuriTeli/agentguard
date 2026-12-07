"""``agentguard serve`` and ``agentguard version``."""

from __future__ import annotations

from pathlib import Path

import typer

from agentguard import __version__
from agentguard.cli._app import app
from agentguard.cli._common import console


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind address (use 0.0.0.0 in containers)."),
    port: int = typer.Option(8000, help="Port."),
    db: Path | None = typer.Option(None, help="SQLite database to serve."),
) -> None:
    """Serve the dashboard and JSON API over a run database."""
    import uvicorn

    from agentguard.api import create_app

    console.print(f"AgentGuard dashboard: http://{host}:{port}/  (API docs: /docs)")
    uvicorn.run(create_app(db), host=host, port=port, log_level="info")


@app.command()
def version() -> None:
    """Print the AgentGuard version."""
    console.print(__version__)

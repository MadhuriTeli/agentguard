"""AgentGuard HTTP API and dashboard host.

Read endpoints expose everything in the run database (suite runs, cases, trajectories,
reports, comparisons, baselines, replays). Mutating endpoints (start a run, replay a
case, pin a baseline) are what make the dashboard interactive; they are

* limited to *registered* agent targets and named chaos profiles — never arbitrary
  ``module:Class`` paths or file paths, so the API cannot be turned into a code- or
  file-access primitive,
* optionally protected by a bearer token (``AGENTGUARD_API_TOKEN``), and
* switchable off entirely (``AGENTGUARD_READONLY=1``).

``agentguard serve`` binds to localhost by default; put a real reverse proxy with auth
in front of it before exposing it any further.
"""

from __future__ import annotations

import logging
import os
import secrets
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from agentguard import __version__
from agentguard.api.schemas import (
    BaselineRequest,
    GateParams,
    ReplayRequest,
    RunRequest,
)
from agentguard.chaos.spec import PROFILES, ChaosSpec
from agentguard.core.harness import HarnessResult
from agentguard.evaluation import (
    RunOptions,
    TargetError,
    get_target,
    list_targets,
    replay_stored_run,
)
from agentguard.evaluation.runner import JUDGE_CHOICES
from agentguard.evaluation.service import run_agent_suites
from agentguard.evaluation.suite_run import SuiteRun
from agentguard.regression.detector import RegressionDetector
from agentguard.regression.gate import QualityGate, QualityGateConfig
from agentguard.reporting import build_report, render_html, render_markdown
from agentguard.reporting.model import case_row
from agentguard.storage import NotFoundError, SQLiteRunRepository

logger = logging.getLogger("agentguard.api")

STATIC_DIR = Path(__file__).parent / "static"
# Judges that need no network access or credentials. "anthropic" is CLI-only on purpose.
API_JUDGES = tuple(j for j in JUDGE_CHOICES if j != "anthropic")

_REPORT_HTML_CSP = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'"
_APP_CSP = (
    "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def create_app(
    db: str | os.PathLike[str] | None = None,
    *,
    token: str | None = None,
    read_only: bool | None = None,
) -> FastAPI:
    """Build the FastAPI application over the run database at ``db``."""
    repo = SQLiteRunRepository(db)
    api_token = token if token is not None else os.environ.get("AGENTGUARD_API_TOKEN") or None
    actions_enabled = not (
        read_only if read_only is not None else _truthy(os.environ.get("AGENTGUARD_READONLY"))
    )

    app = FastAPI(
        title="AgentGuard API",
        version=__version__,
        description="Reliability engineering for AI agents: runs, trajectories, regressions.",
    )
    app.state.repo = repo

    @app.middleware("http")
    async def security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", _APP_CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    def require_actions(request: Request) -> None:
        """Guard for mutating endpoints."""
        if not actions_enabled:
            raise HTTPException(403, "This server is read-only (AGENTGUARD_READONLY).")
        if api_token:
            supplied = request.headers.get("authorization", "")
            expected = f"Bearer {api_token}"
            if not secrets.compare_digest(supplied.encode(), expected.encode()):
                raise HTTPException(401, "Missing or invalid bearer token.")

    def suite_run(ref: str) -> SuiteRun:
        try:
            if ref.startswith("baseline:"):
                return repo.get_baseline(ref.split(":", 1)[1])
            return repo.get_suite_run(ref)
        except NotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    def stored_case(run_id: str) -> tuple[str, HarnessResult]:
        try:
            stored = repo.get_run(run_id)
        except NotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return stored.suite_run_id, stored.result

    # -- meta ---------------------------------------------------------------------

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "schema_version": repo.schema_version,
            "actions_enabled": actions_enabled,
            "auth_required": bool(api_token),
        }

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        targets = []
        for name in list_targets():
            try:
                target = get_target(name)
            except TargetError:
                continue
            targets.append(
                {
                    "name": target.name,
                    "description": target.description,
                    "variants": list(target.variants),
                    "options": list(target.agent_options),
                }
            )
        return {
            "targets": targets,
            "chaos_profiles": {n: p.description for n, p in sorted(PROFILES.items())},
            "judges": list(API_JUDGES),
        }

    # -- suite runs -----------------------------------------------------------------

    @app.get("/api/runs")
    def list_runs(
        limit: int = Query(50, ge=1, le=500), agent: str | None = None
    ) -> list[dict[str, Any]]:
        return [r.as_dict() for r in repo.list_suite_runs(limit=limit, agent=agent)]

    @app.post("/api/runs", dependencies=[Depends(require_actions)])
    def start_run(body: RunRequest) -> dict[str, Any]:
        if body.judge not in API_JUDGES:
            raise HTTPException(422, f"judge must be one of {list(API_JUDGES)}")
        if ":" in body.agent or "/" in body.agent:
            raise HTTPException(422, "Only registered agent targets can be run through the API.")
        options = dict(body.agent_options)
        if body.variant:
            options["variant"] = body.variant
        try:
            run_options = RunOptions(
                chaos=_profile(body.chaos),
                seed=body.seed,
                judge=body.judge,
                agent_options=options,
                label=body.label,
                tags=body.tags,
                case_ids=body.case_ids,
            )
            run = run_agent_suites(body.agent, run_options)
        except (TargetError, ValueError, TypeError, FileNotFoundError) as exc:
            raise HTTPException(422, str(exc)) from exc
        if not run.results:
            raise HTTPException(422, "No cases matched the given tags / case ids.")
        repo.save_suite_run(run)
        logger.info("api run %s agent=%s passed=%s", run.id, run.agent, run.passed)
        return {"id": run.id, "passed": run.passed, "num_cases": len(run.results)}

    @app.get("/api/runs/{ref}")
    def get_run(ref: str) -> dict[str, Any]:
        run = suite_run(ref)
        return {
            "id": run.id,
            "agent": run.agent,
            "label": run.label,
            "created_at": run.created_at,
            "options": run.options,
            "summary": run.to_dict()["summary"],
            "cases": [case_row(r) for r in run.results],
        }

    @app.get("/api/runs/{ref}/gate")
    def run_gate(ref: str, params: GateParams = Depends()) -> dict[str, Any]:
        run = suite_run(ref)
        analysis = (
            RegressionDetector().analyze(suite_run(params.baseline), run)
            if params.baseline
            else None
        )
        result = QualityGate().evaluate(
            run.results,
            num_regressions=analysis.num_regressions if analysis else 0,
            config=QualityGateConfig(
                min_pass_rate=params.min_pass_rate,
                max_contract_failures=params.max_contract_failures,
                max_safety_failures=params.max_safety_failures,
                max_regressions=params.max_regressions,
            ),
        )
        return {
            **result.summary(),
            "baseline_checked": analysis is not None,
            "exit_code": 0 if result.passed else 1,
        }

    def _report(ref: str, baseline: str | None) -> dict[str, Any]:
        run = suite_run(ref)
        base = suite_run(baseline) if baseline else None
        names = {r.trajectory.scenario_name for r in run.results}
        replays = [r for r in repo.list_replays() if r.get("scenario_name") in names]
        return build_report(run, baseline=base, replays=replays)

    @app.get("/api/runs/{ref}/report")
    def report_json(ref: str, baseline: str | None = None) -> dict[str, Any]:
        return _report(ref, baseline)

    @app.get("/api/runs/{ref}/report.md", response_class=PlainTextResponse)
    def report_md(ref: str, baseline: str | None = None) -> str:
        return render_markdown(_report(ref, baseline))

    @app.get("/api/runs/{ref}/report.html", response_class=HTMLResponse)
    def report_html(ref: str, baseline: str | None = None) -> HTMLResponse:
        return HTMLResponse(
            render_html(_report(ref, baseline)),
            headers={"Content-Security-Policy": _REPORT_HTML_CSP},
        )

    # -- cases ----------------------------------------------------------------------

    @app.get("/api/cases/{run_id}")
    def get_case(run_id: str) -> dict[str, Any]:
        suite_run_id, result = stored_case(run_id)
        data = result.to_dict()
        return {
            "suite_run_id": suite_run_id,
            "case": case_row(result),
            "meta": data["meta"],
            "trajectory": data["trajectory"],
            "results": [r.to_dict() for r in result.all_results],
            "metrics": data["metrics"],
            "failure_report": result.failure_report().as_dict(),
            "replays": repo.list_replays(result.trajectory.id),
        }

    @app.post("/api/cases/{run_id}/replay", dependencies=[Depends(require_actions)])
    def replay_case(run_id: str, body: ReplayRequest) -> dict[str, Any]:
        _, original = stored_case(run_id)
        target_name = body.agent or str(original.meta.get("target") or "")
        if ":" in target_name or "/" in target_name:
            raise HTTPException(422, "Only registered agent targets can be replayed.")
        options = dict(body.agent_options)
        if body.variant:
            options["variant"] = body.variant
        try:
            result = replay_stored_run(
                original,
                get_target(target_name),
                agent_options=options,
                judge=body.judge,
                alignment=body.alignment,
            )
        except (TargetError, ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        payload = {**result.as_dict(), "agent_options": options}
        replay_id = repo.save_replay(original.trajectory.id, payload)
        return {
            "id": replay_id,
            **payload,
            "failure_report": (
                result.replayed_run.failure_report().as_dict()
                if result.replayed_run is not None and not result.replayed_passed
                else None
            ),
        }

    # -- regression, baselines ---------------------------------------------------------

    @app.get("/api/compare")
    def compare(baseline: str, candidate: str) -> dict[str, Any]:
        return RegressionDetector().analyze(suite_run(baseline), suite_run(candidate)).as_dict()

    @app.get("/api/baselines")
    def baselines() -> list[dict[str, Any]]:
        return repo.list_baselines()

    @app.post("/api/baselines", dependencies=[Depends(require_actions)])
    def set_baseline(body: BaselineRequest) -> dict[str, Any]:
        try:
            repo.set_baseline(body.name, body.run, body.note)
        except NotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"name": body.name, "run": repo.get_baseline(body.name).id}

    @app.get("/api/replays")
    def replays(run_id: str | None = None) -> list[dict[str, Any]]:
        return repo.list_replays(run_id)

    if STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="dashboard")
    return app


def _profile(name: str | None) -> ChaosSpec | None:
    if not name:
        return None
    if name not in PROFILES:
        raise ValueError(f"Unknown chaos profile {name!r}; choose from {sorted(PROFILES)}")
    return PROFILES[name]

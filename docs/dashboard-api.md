# Dashboard & HTTP API

## Run it

```bash
agentguard serve                                  # http://127.0.0.1:8000
agentguard serve --host 0.0.0.0 --port 9000 --db /data/agentguard.db
agentguard demo --serve                           # demo data + dashboard
```

The dashboard is a dependency-free single-page app served by the same process as the JSON API; it
needs no build step and no CDN.

## Dashboard pages

| Page | Shows |
|---|---|
| **Suite runs** (`#/`) | Every recorded run, newest first; start a new run |
| **Run** (`#/run/<id>`) | Summary, quality-gate status, cases, evaluators, baseline comparison, report links |
| **Case** (`#/case/<run_id>`) | Failure report, full trajectory (calls, results, faults, denials), replay controls and replay history |
| **Compare** | Verdict flips, new failure types, aggregate metrics |
| **Baselines** | Named baselines |

## Security model

| Control | How |
|---|---|
| Bearer token for actions | `AGENTGUARD_API_TOKEN=secret agentguard serve` — mutating endpoints (start run, replay, set baseline) then require `Authorization: Bearer secret`. The dashboard prompts for the token and keeps it for the browser tab only. |
| Read-only mode | `AGENTGUARD_READONLY=1` — disables all mutating endpoints |
| No code loading from requests | Replay accepts only **registered targets**; module paths like `os:system` are rejected (422) |
| Strict inputs | Unknown request fields, over-long strings and invalid names are rejected |
| Headers | Strict Content-Security-Policy on the app and on HTML reports |
| Secrets | API keys/tokens are redacted from stored runs |

Read endpoints are unauthenticated even when a token is set. Bind to `127.0.0.1` (default) or put it
behind your own auth proxy for anything shared. **Always set a token or read-only mode when binding
`0.0.0.0`.**

## Endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/api/health` | `status`, `version`, `actions_enabled`, `auth_required` |
| GET | `/api/meta` | Targets (variants, options), chaos profiles, allowed judges |
| GET | `/api/runs` | List runs (newest first) |
| POST | `/api/runs` 🔒 | Start a run (blocks until finished) |
| GET | `/api/runs/{ref}` | Run detail: `summary`, `cases` (each with `run_id` = trajectory id) |
| GET | `/api/runs/{ref}/gate` | Gate verdict: `exit_code`, `reasons`, `baseline_checked` |
| GET | `/api/runs/{ref}/report` · `.md` · `.html` | Report as JSON / Markdown / self-contained HTML |
| GET | `/api/cases/{run_id}` | Trajectory, failure report, replays |
| POST | `/api/cases/{run_id}/replay` 🔒 | Replay against the original or a patched agent |
| GET | `/api/compare?baseline=…&candidate=…` | Regression analysis |
| GET | `/api/baselines` | List |
| POST | `/api/baselines` 🔒 | Create/update a baseline |
| GET | `/api/replays` | Recent replays |

🔒 = requires the token when one is configured; disabled in read-only mode. `{ref}` accepts a run id,
prefix, `latest` or `baseline:NAME`. Interactive docs: `/docs` (OpenAPI).

### Request bodies

```jsonc
// POST /api/runs
{ "agent": "support_desk", "variant": "resilient", "judge": "offline",   // judge: none | offline
  "chaos": "flaky_tools", "seed": 3, "label": "nightly",
  "tags": ["chaos"], "case_ids": ["sd-happy-001"] }

// POST /api/cases/{run_id}/replay
{ "variant": "resilient", "agent_options": {"max_retries": 3}, "alignment": "tool" }

// POST /api/baselines
{ "name": "main", "run": "latest", "note": "release 1.4" }      // name: [A-Za-z0-9._-]+
```

### Example

```bash
curl -s localhost:8000/api/runs -X POST -H 'content-type: application/json' \
  -H 'Authorization: Bearer secret' -d '{"agent":"support_desk","judge":"offline"}'
curl -s "localhost:8000/api/runs/latest/gate?baseline=baseline:main" | jq '.exit_code, .reasons'
```

> The API's `POST /api/runs` runs synchronously inside the request, which is fine for the bundled
> suites; long suites should use the CLI. The API only runs **registered** targets (no ad-hoc
> `module:Class`) — register yours via [Python API → Custom targets](python-api.md#custom-targets).

## Docker

```bash
docker compose up --build            # dashboard on http://localhost:8000, data in a volume
```

The image runs as a non-root user, stores data in `/data` (`AGENTGUARD_DB=/data/agentguard.db`) and
has a health check on `/api/health`. To set a token: add `AGENTGUARD_API_TOKEN` under
`environment:` in `docker-compose.yml`.

> The Dockerfile and compose file have **not** been build-tested in the authoring environment (no
> Docker daemon was available). The same code path is verified by installing the wheel into a
> clean virtualenv and running it.

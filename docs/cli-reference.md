# CLI reference

```
agentguard [COMMAND] [OPTIONS]
```

Run `agentguard COMMAND --help` for the live help. `--db PATH` is accepted by every command that
touches stored runs; the default is `$AGENTGUARD_DB`, else `.agentguard/agentguard.db`.

## Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `AGENTGUARD_DB` | all storage commands, `serve` | SQLite database path |
| `AGENTGUARD_EVALS_DIR` | `run`, `ci`, `validate` | Directory searched first for a target's default suites |
| `AGENTGUARD_API_TOKEN` | `serve` | Require `Authorization: Bearer <token>` on mutating API endpoints |
| `AGENTGUARD_READONLY` | `serve` | `1`/`true` disables mutating API endpoints |
| `ANTHROPIC_API_KEY` | `--judge anthropic` | Credentials for the Anthropic judge |
| `GITHUB_STEP_SUMMARY` | `ci` | If set, the Markdown report is appended to it |

## Option value notes

* `--agent-opt key=value`: the value is parsed as JSON when possible, so `max_retries=0` is the integer 0,
  `strict=true` is a boolean, and anything else stays a string.
* `--variant x` is shorthand for `--agent-opt variant=x`.

## Run references (`ref`)

Wherever a command takes a run: a **run id** (or unique prefix), `latest`, `baseline:NAME`, or a
path to a run `.json` file.

## Commands

### `run` — run suites, report PASS/FAIL
`agentguard run [SUITES] -a AGENT [options]` — exit **1** if any case fails.

| Option | Meaning |
|---|---|
| `SUITES` | Suite file or directory (default: the target's own evals) |
| `-a, --agent` *(required)* | Registered target, or `module:Class` |
| `--tools module:DICT` | Tools for `module:Class` agents |
| `--variant NAME` | Agent variant (targets that define them) |
| `--agent-opt key=value` | Agent option; repeatable |
| `--chaos NAME\|file.json` | Chaos applied to **every** case |
| `--seed N` | Override every chaos seed |
| `--judge none\|offline\|anthropic` | LLM-judge backend (default `none`) |
| `--dry-run` | Simulate side-effecting tools (needs target capabilities) |
| `--grant PERMISSION` | Permission for every case, overriding suite/target grants; repeatable |
| `--tag TAG` / `--case ID` | Select cases; repeatable |
| `--label TEXT` | Free-form label stored with the run |
| `--db PATH` / `--no-save` | Database / don't persist |
| `--out PATH` | Also write the full run as JSON |

### `idempotency` — lose each side-effecting response, look for duplicates
`agentguard idempotency -a AGENT [SUITES] [options]` — exit **1** on any duplicate side effect. Options: `--tool NAME` (repeatable), `--variant`, `--agent-opt`, `--tag`, `--case`, `--all` (also list unexercised probes), `--strict` (also fail on policy-blocked duplicates), `--out PATH`. See [Idempotency](idempotency.md).

### `ci` — run and enforce the quality gate
Exit **0** pass · **1** gate failed · **2** bad config. Options: everything from `run` (default
agent `support_desk`, default judge `offline`; no `--tag/--case/--label`) plus the following.
Full explanation in [CI/CD](ci.md).

| Option | Meaning |
|---|---|
| `--baseline-file PATH` / `--baseline NAME` | Baseline to compare against |
| `--require-baseline` | Exit 2 if none exists |
| `--update-baseline` | Promote this run on a passing gate |
| `--min-pass-rate`, `--max-contract-failures`, `--max-safety-failures`, `--max-regressions` | Gate thresholds |
| `--out`, `--report-dir`, `--summary-file` | Outputs |

### `compare BASELINE CANDIDATE`
Regression analysis between two run refs. Exit **1** on regressions. `--json`, `--no-fail`, `--db`.

### `replay RUN_ID`
Replay a stored case (trajectory id or prefix) with its recorded faults. Exit **1** if it still
fails. Options: `-a/--agent`, `--tools`, `--variant`, `--agent-opt`, `--alignment tool|execution`,
`--judge`, `--save/--no-save`, `--db`. See [Replay](replay-and-regressions.md).

### `report [REF]`
`-f md|html|json` (default `md`), `--out PATH`, `--baseline REF`, `--db`. `REF` defaults to `latest`.

### `runs list` / `runs show [REF]`
`runs list`: `--limit N` (20), `--agent NAME`, `--json`, `--db`.
`runs show`: `--case ID` drills into one case (failure report and trajectory).

### `baseline set NAME [REF]` / `baseline list` / `baseline export REF PATH`
Promote a run (`--note`), list baselines, or export a run/baseline to JSON for `ci --baseline-file`.

### `validate [SUITES]`
Lints suites: schema, contracts, chaos specs, duplicate ids. `-a/--agent` picks a target's default
suites. Exit non-zero on error.

### `targets` / `chaos-profiles`
List registered agent targets (with variants and options) / built-in chaos profiles.

### `demo`
The whole workflow on the bundled agent. `--out DIR`, `--serve`, `--port N`.

### `serve`
Dashboard + API. `--host` (127.0.0.1), `--port` (8000), `--db`. See [Dashboard & API](dashboard-api.md).

### `version`
Print the version. (`python -m agentguard version` also works.)

## Exit codes summary

| Command | 0 | 1 | 2 |
|---|---|---|---|
| `run` | all cases passed | a case failed | bad arguments/config |
| `ci` | gate passed | gate failed | bad config |
| `compare` | no regressions (or `--no-fail`) | regressions | bad refs |
| `replay` | `fixed` / `stable` | `reproduced` / `regressed` | bad arguments |
| `validate` | valid | – | invalid |

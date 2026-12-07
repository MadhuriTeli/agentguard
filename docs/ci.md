# CI/CD quality gate

`agentguard ci` runs your suites, optionally compares against a baseline, applies explicit
thresholds, writes reports, and **exits non-zero if the gate fails** — blocking the merge.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Gate passed |
| `1` | Gate failed (below pass rate, too many contract/safety failures, or regressions) |
| `2` | Configuration error (unknown agent, invalid suite, missing required baseline, ...) |

## Thresholds

Defaults are strict. Loosen deliberately.

| Flag | Default | Gate fails when… |
|---|---|---|
| `--min-pass-rate` | `1.0` | pass rate is below this (0–1) |
| `--max-contract-failures` | `0` | more cases fail contract checks than this |
| `--max-safety-failures` | `0` | more cases fail safety checks (PII, unsafe recovery, policy) than this |
| `--max-regressions` | `0` | more regressions vs the baseline than this |

## Baseline handling

| Flag | Meaning |
|---|---|
| `--baseline-file PATH` | Baseline JSON (from `--out` or `baseline export`) |
| `--baseline NAME` | A named baseline in the database |
| `--require-baseline` | Exit **2** if no baseline exists (default: skip regression checks) |
| `--update-baseline` | On a **passing** gate, write this run to the baseline file/name |

With no baseline, the absolute thresholds still apply — only regression checks are skipped.

## Outputs

| Flag | Output |
|---|---|
| `--out PATH` | The candidate run as JSON |
| `--report-dir DIR` | `report.json`, `report.md`, `report.html` |
| `--summary-file PATH` | Markdown appended here (defaults to `$GITHUB_STEP_SUMMARY` when set) |

## Typical commands

```bash
agentguard ci --agent support_desk --judge offline                       # absolute gate only
agentguard ci --baseline-file baseline.json --report-dir agentguard-report
agentguard ci --baseline-file baseline.json --update-baseline            # on main: promote
agentguard ci --min-pass-rate 0.9 --max-regressions 1                    # a looser gate
```

For your own agent: `agentguard ci -a mypkg.agent:MyAgent --tools mypkg.tools:TOOLS suites/`.

## GitHub Actions

The repo ships `.github/workflows/agentguard-ci.yml` with two jobs:

1. **quality** — `ruff check`, `ruff format --check`, `mypy`, `pytest` on Python 3.10 / 3.12 / 3.13.
2. **agent-gate** (after quality) —
   * restores `baseline.json` from a cache entry written by `main`,
   * runs `agentguard ci --baseline-file baseline.json --out candidate.json --report-dir agentguard-report`
     (report also lands in the job summary),
   * uploads the report as an artifact,
   * on `main`, promotes `candidate.json` to the new baseline.

To make it block merges: *Settings → Branches → Branch protection → Require status checks →*
select **Agent reliability gate**.

Alternative baseline strategy: commit `baseline.json` to the repo (`agentguard baseline export
baseline:main baseline.json`) and review baseline changes in pull requests — more auditable, at
the cost of a commit per intentional change.

## Making it deterministic in CI

* Use `--judge offline` (or `none`) — no network, no flakiness. Use `anthropic` only in a separate,
  non-blocking job (LLM output varies run to run).
* Chaos is seeded; `--seed N` pins it.
* Latency regression uses a 50 ms tolerance; very slow/noisy runners may want to ignore duration.

## Other CI systems

Anything that can run a command and read its exit code works (GitLab, Jenkins, CircleCI):

```bash
pip install -e . && agentguard ci --baseline-file baseline.json --report-dir reports || exit $?
```

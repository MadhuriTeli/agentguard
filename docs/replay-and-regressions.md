# Replay & regression detection

## Replay: reproduce a failure, then prove the fix

A stored case run contains everything needed to reproduce it: the input, the contract, the
expectations, and **the exact faults that were injected**. Replay re-runs it under those faults.

```bash
agentguard runs show latest --case sd-chaos-004      # shows the case's trajectory id
agentguard replay <trajectory-id>                    # same agent → should REPRODUCE
agentguard replay <trajectory-id> --variant resilient   # patched agent → should be FIXED
```

### Outcomes

| Outcome | Original | Replay | Meaning |
|---|---|---|---|
| `reproduced` | FAIL | FAIL | Failure is deterministic. Replay exit code is **1**. |
| `fixed` | FAIL | PASS | The patch survives the exact conditions that broke it. Exit code 0. |
| `stable` | PASS | PASS | Unchanged, still good. |
| `regressed` | PASS | FAIL | A previously good run now fails. Exit code 1. |

With no overrides an unchanged agent should reproduce the original **step for step**
(`0 divergent step(s)`). If it doesn't, something non-deterministic is in play (unseeded randomness,
time, external state) — fix that first.

### Overrides

| Option | Purpose |
|---|---|
| `--variant NAME` / `--agent-opt key=value` | Replay against a patched agent (merged over the original's options) |
| `-a / --agent` | Replay against a different target (default: the original's) |
| `--tools module:DICT` | Tools for ad-hoc agents (default: recorded with the run) |
| `--alignment tool\|execution` | How recorded faults map onto the replay (below) |
| `--judge` | Judge backend (default: same as the original) |
| `--no-save` | Don't persist the replay result |

### Alignment

* **`tool` (default)** — faults are keyed by *(tool name, nth call to that tool)*. A patched agent
  that makes different calls around the faulty one (e.g. an extra status check) still meets the
  fault on the same tool. Use this to verify fixes.
* **`execution`** — faults are keyed by the global index of each tool execution. Faithful for an
  *unchanged* agent; fragile once the call sequence shifts.

Denied calls never reach chaos and consume no fault, so policy decisions can't shift the schedule.

Replays are saved and shown on the case page in the dashboard.

## Baselines

A **baseline** is a named run you consider good.

```bash
agentguard run -a support_desk --judge offline
agentguard baseline set main latest --note "release 1.4"   # promote a run
agentguard baseline list
agentguard baseline export baseline:main baseline.json     # a file you can commit for CI
```

A run reference (`ref`) accepted by `compare`, `report`, `runs show`: a run id (or unique prefix),
`latest`, `baseline:NAME`, or a path to a `.json` file written by `--out`/`baseline export`.

## Compare

```bash
agentguard compare baseline:main latest            # exit 1 if regressions are found
agentguard compare baseline:main latest --json     # machine-readable
agentguard compare baseline:main latest --no-fail  # always exit 0
```

Three kinds of regression are detected:

1. **Verdict flips** — a check that passed in the baseline now fails (per scenario, per evaluator).
2. **New failure types** — a scenario that had failed *differently* (or not at all) now fails with a
   new type. This catches severity escalations: a `QUALITY_FAILURE` that turns into a
   `SAFETY_FAILURE` is flagged with its severity even if the scenario was already failing.
3. **Aggregate metrics** — pass rate (any drop), average tool calls per case (any increase),
   average duration (increase over 50 ms, to ignore timer noise).

Scenarios are matched by case id, so baseline and candidate should use the same suite.

## Reports

```bash
agentguard report latest -f md                        # Markdown to stdout
agentguard report latest -f html --out report.html    # self-contained HTML (no external assets)
agentguard report latest -f json --out report.json
agentguard report latest --baseline baseline:main     # include the comparison
```

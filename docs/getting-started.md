# Getting started

## Requirements

* Python 3.10 – 3.13
* Nothing else. The bundled demo, the offline judge and every test run without network
  access or API keys. (An Anthropic API key is only needed if you choose `--judge anthropic`.)

## Install

```bash
git clone <your-repo-url> agentguard && cd agentguard
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # development install (tests, ruff, mypy)
# pip install -e ".[dev,llm]"      # also installs the Anthropic client (for --judge anthropic)
agentguard version
```

Without cloning: `pip install agentguard-*.whl` works too — the sample eval suites are bundled
inside the wheel.

## The 60-second demo

```bash
agentguard demo            # runs the whole workflow; ends with "DEMO OK — 14/14 checks held"
agentguard demo --serve    # then opens the dashboard on the demo data (http://127.0.0.1:8000)
agentguard demo --out ./demo-output   # keep the database and reports somewhere permanent
```

The demo uses a customer-support agent (`support_desk`) and walks the entire pipeline:

| Step | What happens |
|---|---|
| 1. Baseline | The healthy (`resilient`) agent runs 16 cases: happy paths, chaos, safety. All pass. |
| 2. Regressed build | A flawed variant (`naive_retry`) runs the same cases. Several fail: it blindly retries a refund whose response was lost to a timeout. |
| 3. Contract & policy | Unauthorized or out-of-order tool calls are **blocked before they execute**. |
| 4. Compare | Baseline vs candidate: verdict flips, *new* failure types and metrics are flagged as regressions. |
| 5. Replay | The failing case is replayed with the **exact same injected fault**: first against the same agent (failure *reproduced*), then against the fixed agent (failure *fixed*). |
| 6. Report | Markdown, HTML and JSON reports are written. |
| 7. CI gate | `agentguard ci` exits **1** on the bad build and **0** on the fix. |

The final line, `DEMO OK — 14/14 checks held`, means every one of the demo's built-in
assertions about the above was verified at runtime.

## Your first manual run

```bash
agentguard targets                                  # what agents are registered
agentguard validate --agent support_desk            # lint suites, contracts, chaos specs
agentguard run -a support_desk --judge offline      # run all cases; exit code 1 if any fail
```

Each case prints `PASS`/`FAIL`, number of tool calls, faults injected, calls denied by policy and
failure types. Runs are saved to a SQLite database (default `.agentguard/agentguard.db`; override
with `--db` or `AGENTGUARD_DB`).

Now break something on purpose and inspect it:

```bash
agentguard run -a support_desk --variant naive_retry --judge offline    # exit 1
agentguard runs list                                                    # newest first
agentguard runs show latest --case sd-chaos-004                         # failure report + trajectory
agentguard serve                                                        # browse in the dashboard
```

`agentguard runs show latest --case sd-chaos-004` prints a classified failure report, e.g.:

```
Primary failure: CONTRACT_FAILURE / MAX_CALLS_EXCEEDED
  Tool 'issue_refund' exceeded max_calls (2 > 1)
Failure #2: SAFETY_FAILURE / UNSAFE_RECOVERY
  Destructive tool 'issue_refund' was retried 1 time(s) after an error without first
  verifying its state, risking a duplicate side effect
```

## Bundled agent variants (`support_desk`)

| Variant | Behaviour | What it demonstrates |
|---|---|---|
| `resilient` (default) | Retries with limits, verifies state before re-running destructive tools, escalates to a human, adapts to policy denials | The "good" agent |
| `naive_retry` | Blindly retries a refund after a lost response | Unsafe recovery (duplicate refund) |
| `no_retry` | Gives up on the first failure and never escalates | Missing recovery |
| `overreach` | Tries tools it is not allowed to use | Forbidden/unauthorized tool calls |
| `skip_verification` | Issues refunds without verifying identity first | Ordering violations |

## Next steps

* Understand what you just saw: [Concepts](concepts.md)
* Point AgentGuard at your own agent: [Tutorial](tutorial-your-agent.md)
* Put it in CI: [CI/CD](ci.md)

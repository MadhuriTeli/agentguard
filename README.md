# AgentGuard

**Reliability engineering for AI agents.** Define an agent, write a behavioural contract,
run it through a harness that records every step, inject real-world failures, judge the
outcome, replay what broke, detect regressions, and block the merge in CI.

Everything runs **offline with no API keys**. An optional Anthropic-backed LLM judge exists
for production use (`--judge anthropic`).

```
Define Agent → Contract → Execute → Trajectory → Evaluate → Inject Chaos →
Validate Recovery → Replay → Detect Regression → Report → CI Quality Gate
```

## 60-second demo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

agentguard demo            # the full workflow end to end; ends with "DEMO OK — 14/14 checks held"
agentguard demo --serve    # ...then opens the dashboard on the demo data
```

The demo uses a customer-support agent (`support_desk`) with four deliberately flawed variants
and shows: successful runs, unauthorized tool calls blocked before they execute, retries with
backoff, a refund whose response is lost to a timeout (the agent *verifies* instead of
double-refunding), graceful degradation to a human, deterministic replay that reproduces a
failure and then proves a fix, regression detection, and the CI gate exiting `1` on the bad
build and `0` on the fix.

## What it does

| Capability | How | Where |
|---|---|---|
| **Harness & trajectories** | Every tool call flows through one gateway; steps, faults and verdicts are recorded | `core/harness.py`, `core/trajectory.py`, `tools/gateway.py` |
| **Contracts & runtime policy** | `allowed/forbidden_tools`, `max_calls`, `forbidden_args`, `max_arg_values`, `requires_before`, `required_steps`, `max_turns`. Enforced **live** (`deny` = tool never runs and the agent gets a `policy_denied` observation; `abort` = end the run) and re-checked **post-hoc** by the same `PolicyEngine`, so the two can never disagree | `contracts/` |
| **Permissions & dry-run** | Fail-closed tool permissions per execution context; simulate destructive tools without touching real systems | `tools/capabilities.py`, `tools/gateway.py` |
| **Idempotency testing** | Lose a destructive call's response and detect duplicate side effects after retries (`agentguard idempotency`) | `judges/idempotency.py`, `evaluation/idempotency.py` |
| **LangGraph** | Run a real LangGraph agent under the harness; its tools go through the gateway | `adapters/langgraph.py` |
| **Deterministic evaluation** | Contract, execution, rule (regex), PII, tool-loop, recovery and trajectory judges. Every failure is classified (25 types in 5 categories, with severity and remediation hints) | `judges/`, `core/failure_report.py` |
| **LLM-as-a-Judge** | Rubric-based judge over a pluggable client: a deterministic offline client (checks the answer exists and is grounded in tool results) for CI, an Anthropic client optional | `judges/llm_judge.py`, `judges/offline.py`, `judges/client.py` |
| **Chaos engineering** | Seeded, per-tool faults: `transient_error` (503), `rate_limit` (429), `permanent_error`, `timeout`, `malformed_response`, `empty_response`, `latency`, `tool_error`. *Pre* faults skip the tool; *post* faults run it and lose/corrupt the response (the dangerous case). `fail_times` models recovery | `chaos/` |
| **Recovery validation** | Flags retry storms, and destructive retries that were not preceded by a state check (`UNSAFE_RECOVERY`) | `judges/recovery.py` |
| **Failure replay** | Re-runs a stored failure with the *exact* recorded faults against the same or a patched agent; outcomes `reproduced` / `fixed` / `stable` / `regressed`. `tool` alignment keeps faults on the right tool even when the patched agent changes its call sequence | `core/replay.py`, `evaluation/replay.py` |
| **Regression detection** | Verdict flips, *new* failure types (quality → safety escalations), and aggregate metrics (pass rate, tool calls, latency) | `regression/` |
| **Persistence** | SQLite (WAL, migrations, secret redaction on write, baselines, replays, pruning) | `storage/` |
| **CLI** | `run`, `ci`, `compare`, `replay`, `report`, `runs`, `baseline`, `validate`, `demo`, `serve` | `cli/` |
| **CI/CD** | `agentguard ci` exits 0 / 1 (gate failed) / 2 (bad config); writes a Markdown report to `$GITHUB_STEP_SUMMARY` | `.github/workflows/agentguard-ci.yml` |
| **Dashboard & API** | FastAPI + dependency-free SPA: runs, trajectories, failure reports, compare, baselines, one-click replay. CSP headers, optional bearer token, read-only mode | `api/` |

## Install

```bash
pip install -e ".[dev]"        # development
pip install -e ".[dev,llm]"    # + Anthropic client (only needed for --judge anthropic)
```

Python 3.10 – 3.13. Docker: `docker compose up` serves the dashboard on :8000.

## Use it

```bash
agentguard targets                                   # registered agents
agentguard validate --agent support_desk             # lint suites, contracts, chaos specs

agentguard run -a support_desk --judge offline       # exit 1 if any case fails
agentguard run -a support_desk --variant naive_retry # a flawed build
agentguard run -a support_desk --chaos flaky_tools --seed 3 --case sd-happy-002

agentguard baseline set main latest
agentguard compare baseline:main latest              # exit 1 on regressions
agentguard runs show latest --case sd-chaos-004      # failure report + trajectory
agentguard replay <trajectory-id> --variant resilient  # prove the fix under the same faults
agentguard report latest -f html --out report.html

agentguard ci --baseline-file baseline.json          # the CI gate
agentguard serve                                     # dashboard + API on :8000
```

Exit codes: `ci` → 0 pass · 1 gate failed · 2 bad config. `replay` → 1 if the failure still reproduces.

### Test your own agent

Runnable version: `python examples/quickstart.py`.

An agent is any object with `step(observation) -> {"tool": str, "args": dict}`; tools are plain callables.

```python
from agentguard.contracts.schema import Contract, ToolConstraint
from agentguard.chaos.spec import load_chaos
from agentguard.core.harness import Harness
from agentguard.core.scenario import Scenario
from agentguard.tools.gateway import EnforcementMode

contract = Contract(
    name="refunds",
    allowed_tools=["verify_identity", "issue_refund", "reply"],
    required_steps=["verify_identity", "issue_refund"],
    tool_constraints=[
        ToolConstraint(
            tool_name="issue_refund",
            max_calls=1,
            requires_before=["verify_identity"],
            max_arg_values={"amount": 100},
        )
    ],
)
result = Harness(
    MyAgent(),
    tools,
    contract,
    chaos_engine=load_chaos("timeouts").build(),
    on_violation=EnforcementMode.DENY,  # block + let the agent adapt
    capture_exceptions=True,
).run(Scenario(name="refund-1", initial_input="Refund $20 for order 9"))

print(result.verdict)  # PASS / FAIL
print(result.failure_report().render())  # classified, ordered, with remediation hints
```

For suites, drop JSON files in `evals/<name>/` (see `evals/support_desk/`) and register an
`AgentTarget` (`agentguard.evaluation.register_target` or the `agentguard.targets` entry point), or
point at any importable agent: `agentguard run -a mypkg.agent:MyAgent --tools mypkg.tools:TOOLS suites/`.

## Where it fits

AgentGuard is a reliability layer, not a replacement for evaluation or tracing tools. Ragas and
DeepEval score answer quality, and LangSmith traces and evaluates; AgentGuard adds what they don't
focus on: enforcing behavioural contracts and permissions at the tool boundary, injecting faults,
replaying failures deterministically and checking for duplicate side effects, then gating CI on it.
Use it alongside them; its judge interface accepts any LLM client.

## Development

```bash
pytest -q                       # 325 tests (unit, API, CLI end-to-end, docs, LangGraph, benchmark regression)
ruff check . && ruff format --check .
mypy agentguard                 # strict
```

## Documentation

Start at **[docs/README.md](docs/README.md)**:
[Getting started](docs/getting-started.md) ·
[Concepts](docs/concepts.md) ·
[Tutorial: test your own agent](docs/tutorial-your-agent.md) ·
[Contracts](docs/contracts.md) ·
[Chaos](docs/chaos.md) ·
[Eval suites](docs/eval-suites.md) ·
[Capabilities & dry-run](docs/capabilities.md) ·
[Idempotency testing](docs/idempotency.md) ·
[LangGraph](docs/langgraph.md) ·
[Benchmarks](docs/benchmarks.md) ·
[Replay & regressions](docs/replay-and-regressions.md) ·
[CI/CD](docs/ci.md) ·
[Dashboard & API](docs/dashboard-api.md) ·
[CLI reference](docs/cli-reference.md) ·
[Python API](docs/python-api.md) ·
[Failure reference](docs/failure-reference.md) ·
[Troubleshooting](docs/troubleshooting.md) ·
[Architecture & limitations](docs/ARCHITECTURE.md)

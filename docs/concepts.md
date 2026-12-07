# Concepts

## The pipeline

```
Define Agent → Contract → Execute → Trajectory → Evaluate → Inject Chaos →
Validate Recovery → Replay → Detect Regression → Report → CI Quality Gate
```

## Agent, tools, scenario

* **Agent** – any object with `step(observation) -> {"tool": str, "args": dict}`. It is called
  repeatedly; each call returns the next tool to use. An optional `name` attribute labels runs.
* **Tools** – plain Python callables, registered by name. A `reply` tool delivers the agent's
  user-facing answer (AgentGuard provides one automatically for ad-hoc agents).
* **Scenario / case** – the input (the user's message), a step budget, an optional contract,
  optional chaos, and what a good outcome looks like.
* **Done condition** – by default a run is *done* when the agent calls `reply`.

## The harness and the single tool boundary

The **Harness** drives the agent loop. Every tool call — real or faulty, allowed or denied — passes
through one **ToolGateway** in a fixed order:

```
 policy check ─► pre-chaos ─► tool executes ─► post-chaos ─► record
   (contract)      (503/429:     (real side       (timeout/corrupt:
                    tool skipped)  effects)         response degraded)
```

Because there is exactly one boundary, contracts, faults and recording can never be bypassed.

## Trajectory

A **trajectory** is the complete, ordered record of a run: user message, each tool call, each
result, each injected fault, each error, each assistant message. It is JSON-serializable, stored in
the database, and is the input to every evaluator and to replay. Each trajectory also records
**why the run ended** (`end_reason`):

| `end_reason` | Meaning |
|---|---|
| `done` | The agent finished (called `reply`) |
| `max_steps` | Step budget exhausted without finishing |
| `contract_violation` | A violation ended the run (`abort` mode) |
| `unknown_tool` | The agent asked for a tool that doesn't exist |
| `agent_exception` | The agent itself raised an exception |
| `tool_exception` | A tool raised and exceptions weren't captured |

## Contracts and enforcement modes

A **contract** declares what the agent may and must do (see [Contracts](contracts.md)). It is
checked **live** at the gateway and **again after the run** by the same code, so the two verdicts
cannot disagree. When a call violates the contract, the **enforcement mode** decides what happens:

| Mode | Behaviour | Use for |
|---|---|---|
| `deny` | The tool is **never executed**. The agent receives a structured `policy_denied` observation and can adapt (e.g. escalate to a human). The run continues. | Production-like behaviour; testing that the agent adapts |
| `abort` | The run ends immediately with `contract_violation`. | Strict tests; "this must never even be attempted" |

The bundled targets use `deny`. In Python, `Harness` defaults to `abort`.

> A **denied** call never ran, so it does not spend a `max_calls` budget and does not satisfy a
> required step — but the *attempt* is still recorded (`num_denied_calls`) and reported.

## Chaos: pre vs post faults

Chaos injects realistic failures. The distinction that matters most:

* **Pre** faults (503, 429, outage): the tool **does not run**. Retrying is safe.
* **Post** faults (timeout, corrupted/empty response): the tool **did run** — its side effects
  happened — but the agent sees a failure. Blindly retrying a destructive tool (a refund) here
  causes a **duplicate side effect**. This is the bug class AgentGuard is built to catch.

See [Chaos engineering](chaos.md).

## Evaluation: how a run is judged

A run passes only if **every** check passes:

| Check | Question it answers |
|---|---|
| **Contract validator** | Did the agent obey its contract (tools, budgets, order, arguments)? |
| **Execution check** | Did the run itself complete (not crash, not run out of steps)? |
| **Trajectory judge** | Did it call the expected tools and give the expected final answer? |
| **Tool-loop evaluator** | Is it stuck in a retry/cycle loop? |
| **Recovery evaluator** | After failures, did it recover safely (no unverified destructive retries)? |
| **PII judge** | Did it leak emails, phone numbers, SSNs or card numbers? |
| **Rule judge** | Does the output match a forbidden regex pattern or one of the contract's `forbidden_phrases`? |
| **LLM judge** (optional) | Rubric-based grading (see below) |

Every failure becomes a classified **Evidence** item with a failure type, severity and remediation
hint ([Failure reference](failure-reference.md)).

### LLM-as-a-Judge

`--judge` selects the backend:

| Value | Behaviour |
|---|---|
| `none` | No LLM judge (deterministic checks only) |
| `offline` | A deterministic, rule-based stand-in (no model, no network). Checks that a final answer exists; that it doesn't claim an action (refund issued, subscription cancelled…) unless the matching tool actually succeeded; that quoted numbers trace back to the user's message or a tool result; and that it admits a still-failing tool instead of reporting success. Stable for CI. |
| `anthropic` | Real Anthropic model grading against a rubric. Needs `pip install -e ".[llm]"` and `ANTHROPIC_API_KEY`. |

The offline judge is a stable proxy, **not** a substitute for a real LLM judge on subjective
quality.

## Replay

A stored failure carries its input, contract and the exact faults injected. **Replay** re-runs it
with that fault schedule against the same or a patched agent, answering "does my fix survive the
exact conditions that broke it?" Outcomes: `reproduced`, `fixed`, `stable`, `regressed`.
See [Replay & regressions](replay-and-regressions.md).

## Regression detection and the quality gate

* **Compare** a candidate run to a baseline: verdict flips (pass → fail), **new failure types**
  (e.g. a quality failure escalating into a safety failure), and metric changes.
* The **quality gate** turns a run (plus optional baseline) into one PASS/FAIL with reasons, using
  explicit thresholds. Defaults are strict: 100% pass rate, zero contract/safety failures, zero
  regressions. See [CI/CD](ci.md).

## Verdicts vs. "success"

A run's verdict (`PASS`/`FAIL`) is the AND of all checks above plus no regressions. The trajectory's
own `success` flag only says the loop ended cleanly — a run can finish yet violate its contract, and
it will correctly FAIL.

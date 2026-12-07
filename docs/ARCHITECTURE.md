# Architecture

```
            CLI (typer)            API + dashboard (FastAPI)
                 \                      /
                  evaluation/  (suites, SuiteRunner, targets, replay_stored_run)
                         |
   ┌─────────────────────┼──────────────────────────┐
 reporting/          core/harness  ── adapters/ (agent boundary)
 regression/              |
 storage/ (SQLite)   tools/gateway ── contracts/policy  (live enforcement)
                          |       └── chaos/engine      (faults, seeded)
                     core/trajectory  ← judges/ (post-hoc evaluation)
```

Dependencies point downward: `core` knows nothing about storage, the CLI or the API.

## The one invariant: a single tool boundary

Every tool call goes through `ToolGateway.execute`, in a fixed order:
policy check → pre-chaos → tool → post-chaos → record. That gives one place to enforce
contracts, inject faults and capture the trajectory, and makes replay possible.

## Decisions worth knowing

* **Live and post-hoc contract checks share one implementation** (`PolicyEngine`). The
  `ContractValidator` replays the same bookkeeping over the finished trajectory;
  `test_live_and_posthoc_verdicts_agree_for_every_enforcement_mode` guards it.
* **Denied calls never executed**, so they don't spend a `max_calls` budget or satisfy a
  required step — but they still count as an *attempt* (`num_denied_calls`, and the recovery
  judge still flags an unverified destructive retry that policy happened to block).
* **Pre vs post faults.** A `timeout` runs the tool and loses the response; a `503` never runs
  it. Conflating them hides the duplicate-side-effect bug class that matters most.
* **Replay keys faults by (tool, nth call)** by default, not by step index, so a patched agent
  that makes extra calls still meets the fault on the right tool. `execution` alignment is
  available for faithful replay of an unchanged agent.
* **Verdicts, not loop state.** `HarnessResult.passed` = contract ∧ execution ∧ every judge
  (∧ no regressions vs an optional baseline). `Trajectory.success` only says the loop ended.
* **Determinism.** Chaos RNG is consumed only for eligible faults; offline judge is rule-based.
  Same seed + same agent ⇒ identical trajectory.
* **Security.** Secrets are redacted when persisting; the API never imports code from a request
  (replay only accepts registered targets); mutations can require a bearer token
  (`AGENTGUARD_API_TOKEN`) or be disabled (`AGENTGUARD_READONLY=1`); strict CSP; strict request models.

## Extending

* **New fault:** subclass `chaos.faults.Fault` (set `phase`), add it to `FAULT_TYPES` in `chaos/spec.py`.
* **New evaluator:** subclass `core.evaluator.Evaluator`; emit `Evidence` with a `FailureType`
  and it automatically appears in failure reports, gates and regression analysis.
* **New agent framework:** implement `adapters.base.AgentAdapter` (one `run` method).

## Known limitations / technical debt

* The Anthropic judge/client is covered by unit tests against a fake transport only; it has not
  been exercised against the live API (no key in this environment).
* The offline judge is a deterministic grounding/rubric heuristic — a CI-stable stand-in, not a
  replacement for a real LLM judge on subjective quality.
* SQLite is single-node. The `RunRepository` protocol is the seam for Postgres; none is implemented.
* Runs execute synchronously in-process (API `POST /api/runs` blocks until done). Fine for the
  bundled suites; a job queue would be needed for long suites.
* Agents are synchronous (`step()`); there is no async adapter yet.
* Token/cost metrics are intentionally absent: nothing measures them without an LLM-backed adapter.
* The dashboard is a dependency-free SPA tested through the API and a browser smoke check,
  not with a JS test suite.

# AgentGuard documentation

AgentGuard is reliability engineering for AI agents: contracts, chaos, evaluation, replay,
regression detection and a CI quality gate. It runs fully offline — no API keys needed.

**New here? Read in this order:**

| # | Page | You will learn |
|---|---|---|
| 1 | [Getting started](getting-started.md) | Install, run the 60-second demo, read the output |
| 2 | [Concepts](concepts.md) | The mental model: trajectories, verdicts, enforcement, how a run is judged |
| 3 | [Tutorial: test your own agent](tutorial-your-agent.md) | Write an agent, a suite and a contract; break it; replay; gate it |

**Reference and guides:**

| Page | Purpose |
|---|---|
| [Contracts](contracts.md) | Every contract rule, with examples, and how live enforcement works |
| [Chaos engineering](chaos.md) | Fault types, specs, built-in profiles, determinism |
| [Eval suites](eval-suites.md) | The JSON format for cases, expectations, contracts and chaos |
| [Capabilities & dry-run](capabilities.md) | Tool permissions, fail-closed enforcement, simulating destructive tools |
| [Idempotency testing](idempotency.md) | Lost responses, duplicate side effects, the `idempotency` probe |
| [LangGraph integration](langgraph.md) | Run a real LangGraph agent under the harness |
| [Benchmarks](benchmarks.md) | Detection, false positives, replay determinism, overhead, with scope and limits |
| [Replay & regressions](replay-and-regressions.md) | Reproduce failures, prove fixes, compare runs, baselines |
| [CI/CD](ci.md) | The quality gate, exit codes, GitHub Actions, baselines in CI |
| [Dashboard & HTTP API](dashboard-api.md) | Serving, endpoints, auth, read-only mode, Docker |
| [CLI reference](cli-reference.md) | Every command and option |
| [Python API](python-api.md) | Using the harness, chaos and judges as a library; custom targets |
| [Failure reference](failure-reference.md) | All 25 failure types: meaning, severity, what to do |
| [Troubleshooting](troubleshooting.md) | Common errors and fixes |
| [Architecture](ARCHITECTURE.md) | Design decisions, extension points, known limitations |

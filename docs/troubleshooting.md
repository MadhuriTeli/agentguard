# Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Unknown agent target 'x'. Known: …` | Name isn't registered | Use `module:Class`, or register a target ([Python API](python-api.md#custom-targets)) |
| `Cannot import agent 'pkg.mod:Cls'` | Module isn't on `sys.path` | `export PYTHONPATH=<dir containing pkg>` or `pip install -e .` your package |
| `Expected 'module:Class'` | Missing `:` in `-a` | `-a mypkg.agent:MyAgent` |
| Every case fails with `wrong_tool` / `end_reason=unknown_tool` | Your registered target's tools lack **`reply`** (ad-hoc agents get one automatically) | Add `"reply": lambda message: {"message": message}` to `build_tools()` |
| `TypeError: __init__() got an unexpected keyword argument 'variant'` | `--variant`/`--agent-opt` are passed to your agent constructor as keyword args | Accept `**kwargs` in `__init__` |
| Case ends with `max_steps` / `MAX_TURNS_EXCEEDED` | The agent never called `reply`, or loops | Make the agent finish via `reply`, raise `max_steps`, or set a custom `is_done` |
| `Suite … is invalid` / unknown field errors | Suites and contracts reject unknown keys (typos fail loudly) | Fix the key named in the error; run `agentguard validate` |
| `No such file … evals` / "no default eval suites" | Ad-hoc agents have no default suites | Pass the suites path: `agentguard run -a … path/to/suite.json` |
| `agentguard run --chaos flaky_tools` fails many cases | Blanket chaos hits cases whose contracts cap `max_calls` tightly — by design | Target cases (`--case`/`--tag`) or use per-case `chaos` in the suite |
| `replay` says `REPRODUCED` but you expected `FIXED` | The patched agent still fails under the same faults | Read the failure report printed under it; `--alignment execution` only for unchanged agents |
| `replay` shows many divergent steps for an **unchanged** agent | Non-determinism (unseeded randomness, wall-clock, external state) | Remove it from the agent/tools; pin `seed` |
| `replay` on an ad-hoc agent can't find tools (older runs) | Run predates recorded tool paths | Pass `--tools module:DICT` explicitly |
| Unsafe retries aren't flagged for my agent | No `destructive_tools` declared (ad-hoc agents declare none) | Register a target with `destructive_tools` / `verification_tools` |
| `ci` exits 2 | Config problem: unknown agent, invalid suite, or `--require-baseline` with no baseline | Read the message; drop `--require-baseline` on first run |
| `ci` exits 1 on first run in a new repo | Absolute thresholds apply even without a baseline | Fix failures, or loosen with `--min-pass-rate` etc. |
| `--judge anthropic` fails | Missing extra or key | `pip install -e ".[llm]"` and set `ANTHROPIC_API_KEY` |
| API returns 401/403 on POST | Token required, or read-only mode | Send `Authorization: Bearer <token>`; unset `AGENTGUARD_READONLY` |
| API `POST /api/runs` → 422 | Unknown field, or `judge` not in `none|offline`, or unregistered agent | Check `/api/meta` for valid targets/judges |
| Dashboard shows no runs | Pointing at a different DB | `agentguard serve --db …` must match the `--db`/`AGENTGUARD_DB` you ran with |
| `database is locked` | Another process holds a write | Retry; SQLite is single-node (WAL lets readers proceed) |

## Debugging a failing case

```bash
agentguard runs show latest --case <id>        # failure report + full trajectory
agentguard serve                               # same, in the dashboard
agentguard run -a … --case <id> --no-save      # fast iteration on one case
```

In the trajectory, read the steps in order: `tool_call` → `fault_injected` (if any) → `tool_result`.
A `tool_result` flagged `denied` means policy blocked the call; the preceding `error` step names
the violated rule.

## Getting more help

* Concepts: [concepts.md](concepts.md) · Failure meanings: [failure-reference.md](failure-reference.md)
* Run `agentguard COMMAND --help`
* Behaviour is pinned by the test-suite: `tests/` (start with `tests/e2e/test_full_workflow.py`)

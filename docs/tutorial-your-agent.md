# Tutorial: test your own agent

You will write a small agent, a tools module and a suite; run it healthy; break it under chaos;
**replay** the failure; prove the fix; and gate it in CI. Every command below was run as written.
The files already exist in `examples/my_agent/` — read them while following along.

## 1. The agent

`examples/my_agent/agent.py`: anything with `step(observation) -> {"tool", "args"}`.

```python
class OrderBot:
    name = "order_bot"

    def __init__(self, max_retries: int = 1, **_):
        self.max_retries = int(max_retries)
        self._lookups = 0

    def step(self, observation):
        if self._lookups == 0 or (
            is_error_result(observation)
            and observation.get("retryable")
            and self._lookups <= self.max_retries
        ):
            self._lookups += 1
            return {"tool": "lookup_order", "args": {"order_id": "12345"}}
        if is_error_result(observation):
            return {"tool": "reply", "args": {"message": "Sorry, I can't reach orders right now."}}
        return {"tool": "reply", "args": {"message": f"Order 12345 is {observation['status']}."}}
```

* The first observation is the user's message; afterwards it is the **previous tool's result**.
* Failures arrive as `{"error": ..., "error_type": ..., "retryable": bool}` dicts. Use
  `agentguard.core.observations.is_error_result` to detect them.
* Agent options (`max_retries`) are set from the CLI with `--agent-opt max_retries=0`. Accept
  `**kwargs` so unknown options don't crash construction.

## 2. The tools

`examples/my_agent/tools.py`: a dict of plain callables. A `reply` tool is added automatically.

```python
TOOLS = {"lookup_order": lambda order_id: {"order_id": order_id, "status": "in transit"}}
```

## 3. The suite and contract

`examples/my_agent/suite.json` has two cases: a normal lookup (`max_calls: 1`) and one where the
first `lookup_order` fails with a 503 (the contract allows up to 3 calls). See
[Eval suites](eval-suites.md).

```bash
export PYTHONPATH=examples        # so `my_agent` is importable (use your own package path)
agentguard validate examples/my_agent/suite.json
# OK 1 suite(s), 2 case(s) valid in examples/my_agent/suite.json
```

## 4. Run it healthy

```bash
agentguard run -a my_agent.agent:OrderBot --tools my_agent.tools:TOOLS \
  examples/my_agent/suite.json --judge offline
```

```
 ob-001  PASS   2 tools  0 faults
 ob-002  PASS   3 tools  1 faults        # 1 injected 503, the agent retried and recovered
2/2 passed (100%)          # exit code 0
```

`-a module:Class` works for any importable class — no registration. `--tools module:DICT` points to
the tools dict.

## 5. Break it

An agent that never retries:

```bash
agentguard run -a my_agent.agent:OrderBot --tools my_agent.tools:TOOLS \
  examples/my_agent/suite.json --agent-opt max_retries=0 --judge offline
```

```
 ob-001  PASS
 ob-002  FAIL   wrong_final_answer       # exit code 1
1/2 passed (50%)
```

Look at it in detail:

```bash
agentguard runs show latest --case ob-002
```

## 6. Replay: reproduce, then prove the fix

Find the trajectory id (shown by `runs show`), then:

```bash
# Same agent, same recorded fault → must reproduce (exit code 1: still failing)
agentguard replay <trajectory-id> --agent-opt max_retries=0
#   Replay of ob-002: REPRODUCED (original FAIL → replay FAIL; 0 divergent step(s))

# Patched agent, same recorded fault → proves the fix
agentguard replay <trajectory-id> --agent-opt max_retries=1
#   Replay of ob-002: FIXED (original FAIL → replay PASS; 5 divergent step(s))
```

The tools path is recorded with the run, so replay needs no extra flags (override with `--tools`).
"Divergent steps" are where the fixed agent behaved differently — expected when fixing.

## 7. Baseline, compare, gate

```bash
agentguard run -a my_agent.agent:OrderBot --tools my_agent.tools:TOOLS examples/my_agent/suite.json \
  --judge offline --label good
agentguard baseline set main latest

agentguard run -a my_agent.agent:OrderBot --tools my_agent.tools:TOOLS examples/my_agent/suite.json \
  --agent-opt max_retries=0 --judge offline --label bad       # exit 1
agentguard compare baseline:main latest                      # exit 1: ob-002 regressed
```

Add `agentguard ci ...` to your pipeline to enforce this automatically — see [CI/CD](ci.md).

## 8. Make it stricter: register a target

Ad-hoc `module:Class` agents are the quickest start, but AgentGuard doesn't know which of your
tools are **destructive** or **verification** tools, so unsafe-retry detection is off. To enable
it, register a target — see [Python API → Custom targets](python-api.md#custom-targets).

# Python API

Everything the CLI does is available as a library. Runnable end-to-end example:
`python examples/quickstart.py`.

## Harness: run one scenario

```python
from agentguard.chaos.engine import ChaosEngine
from agentguard.chaos.faults import TimeoutFault
from agentguard.contracts.schema import Contract, ToolConstraint
from agentguard.core.harness import Harness
from agentguard.core.scenario import Scenario
from agentguard.judges.recovery import RecoveryEvaluator
from agentguard.tools.gateway import EnforcementMode

contract = Contract(
    name="refunds",
    allowed_tools=["verify_identity", "issue_refund", "get_refund_status", "reply"],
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
    agent,  # object with step(observation) -> {"tool", "args"}
    tools,  # {"name": callable}; must include "reply"
    contract,
    chaos_engine=ChaosEngine([TimeoutFault(tools=["issue_refund"], fail_times=1)], seed=1),
    evaluators=[
        RecoveryEvaluator(
            destructive_tools=frozenset({"issue_refund"}),
            verification_tools=frozenset({"get_refund_status"}),
        )
    ],
    on_violation=EnforcementMode.DENY,  # default is ABORT
    capture_exceptions=True,  # tool exceptions become error observations
).run(Scenario(name="refund-1", initial_input="Refund $20 for order 9", max_steps=12))
```

### `Harness(...)` parameters

| Parameter | Default | Meaning |
|---|---|---|
| `agent` | – | Anything with `step(observation)`, or an `AgentAdapter` |
| `tools` | – | `dict[str, callable]`; a `reply` tool is how the agent finishes |
| `contract` | `None` | Enforced live and verified post-hoc |
| `chaos_engine` | `None` | `ChaosEngine` (or a replay schedule) |
| `evaluators` | `[]` | Extra `Evaluator`s (judges) |
| `baseline` | `None` | A prior `RunResult` for regression detection |
| `on_violation` | `ABORT` | `EnforcementMode.DENY` or `ABORT` |
| `capture_exceptions` | `False` | Turn tool exceptions into `tool_exception` observations |
| `capabilities` | `None` | `CapabilityRegistry`; see [Capabilities](capabilities.md) |
| `permissions` | `None` | Grants held by this context (fail-closed with a registry) |
| `dry_run` | `False` | `True` or tool names: simulate side-effecting tools |

`Scenario(name, initial_input, max_steps=…, is_done=None)` — `is_done(trajectory) -> bool`; default
stops when the agent calls `reply` (`agentguard.core.scenario.stop_after_tool("tool", ...)` to customise).

### `HarnessResult`

| Member | Meaning |
|---|---|
| `passed` / `verdict` | AND of every check, and no regressions |
| `trajectory` | Full `Trajectory`; `.end_reason`, `.steps`, `.tool_calls()` |
| `contract_result`, `execution_result`, `capability_result` | The built-in checks (`capability_result` only with a registry) |
| `all_results` | contract + execution + every evaluator |
| `metrics` | duration, steps, tool calls (per tool), faults injected, live violations, denied calls |
| `failure_report()` | Classified failures; `.render()` prints it |
| `to_dict()` / `from_dict()` | Lossless JSON round-trip |

## Chaos in code

```python
from agentguard.chaos.spec import load_chaos, PROFILES

engine = load_chaos("timeouts").build()  # built-in profile
engine = load_chaos(
    {
        "seed": 3,
        "faults": [  # or a dict / JSON file path
            {"type": "transient_error", "tools": ["lookup_order"], "fail_times": 2}
        ],
    }
).build()
```

Or construct faults directly (`TransientErrorFault`, `RateLimitFault`, `PermanentErrorFault`,
`TimeoutFault`, `MalformedResponseFault`, `EmptyResponseFault`, `ToolErrorFault`, `LatencyFault`
from `agentguard.chaos.faults`). `LatencyFault(sleeper=...)` accepts an injectable sleep so tests
never really wait. See [Chaos](chaos.md).

## Custom targets

A **target** teaches AgentGuard how to build your agent and tools and what its tools *mean*. It
unlocks `--variant`, registered-name use in the CLI/API/dashboard, replay, and — crucially —
**unsafe-retry detection** (which tools are destructive, which verify state).

```python
from agentguard.evaluation import AgentTarget, register_target


def build_tools():
    # Fresh tools (and fresh state) per case, so cases can't leak into each other.
    # Registered targets MUST provide the "reply" tool themselves.
    return {**TOOLS, "reply": lambda message: {"message": message}}


register_target(
    AgentTarget(
        name="order_bot",
        build_agent=OrderBot,  # called as OrderBot(**agent_options)
        build_tools=build_tools,
        description="Order status bot",
        destructive_tools=frozenset({"issue_refund"}),  # side-effecting; retries are dangerous
        verification_tools=frozenset({"get_refund_status"}),  # state checks that make a retry safe
        agent_options=("max_retries",),
        variants=("resilient", "naive"),  # optional: names for --variant
        evals_subdir="order_bot",  # default suites: <evals root>/order_bot/
        on_violation=EnforcementMode.DENY,  # default DENY for targets
        capture_exceptions=True,  # default True for targets
    )
)
```

Then: `agentguard run -a order_bot` (suites from `evals_subdir`, or pass a path).

To make it available without importing your module first, expose it through an entry point so
AgentGuard can discover it:

```toml
# your pyproject.toml
[project.entry-points."agentguard.targets"]
order_bot = "mypkg.agentguard_target:target"      # an AgentTarget, or a callable returning one
```

Other `AgentTarget` knobs: `is_done`, `max_consecutive_same_tool` (3) and `max_tool_retries` (2)
(tune the loop detector to how often your agent *legitimately* retries), `forbidden_patterns`
(regexes the rule judge flags in output).

> Note: `--variant` is passed to your agent factory as `variant=...`; your agent class must accept
> it (or `**kwargs`).

## Running suites from Python

```python
from pathlib import Path
from agentguard.evaluation import RunOptions
from agentguard.evaluation.service import run_agent_suites

run = run_agent_suites("order_bot", RunOptions(judge="offline", seed=3), suites=Path("suites/"))
for r in run.results:
    print(r.trajectory.scenario_name, r.verdict)
```

## Storage

```python
from agentguard.storage import SQLiteRunRepository

repo = SQLiteRunRepository("runs.db")  # WAL mode, schema migrations, secrets redacted on write
```

## Replay and regression

```python
from agentguard.core.replay import ReplaySession
from agentguard.regression.detector import RegressionDetector
```

`ReplaySession(agent, tools, contract, evaluators, alignment="tool").replay(original_result)` returns
a `ReplayResult` (`.outcome`, `.deterministic`, `.divergences`, `.replayed_run`).
`RegressionDetector().analyze(baseline_suite_run, candidate_suite_run)` returns a
`RegressionAnalysis` (`.has_regressions`, `.regressed_scenarios`, `.new_failures`).

## Agent adapters

`agentguard.adapters.base.AgentAdapter` is a one-method protocol (`name`, `run(observation, context)
-> AgentExecution`) for wrapping agent frameworks. `NativeAgentAdapter` (used automatically) wraps
`step()`-style agents.

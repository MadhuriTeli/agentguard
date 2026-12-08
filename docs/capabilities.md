# Capabilities, permissions and dry-run

A **capability registry** says what each tool *is* and what an execution context may do with it. One
declaration drives four things: permission enforcement, dry-run, the idempotency check and the
recovery judge's list of destructive tools.

```python
from agentguard.tools.capabilities import CapabilityRegistry, Effect, ToolCapability

registry = CapabilityRegistry(
    tools={
        "lookup_order": ToolCapability(),  # read-only, no permission needed
        "get_refund_status": ToolCapability(verifies=True),  # state check: makes retries safe
        "issue_refund": ToolCapability(
            effect=Effect.DESTRUCTIVE,
            permissions=frozenset({"refund:issue"}),
            idempotency_key_args=("order_id",),  # what identifies "the same refund"
            idempotency_arg="idempotency_key",  # the argument carrying a client key
            simulate=lambda order_id, amount, **_: {"refund_id": "R-DRYRUN", "amount": amount},
        ),
    },
    strict=False,  # True: tools with no declaration are denied
)
```

| Field | Meaning |
|---|---|
| `effect` | `READ`, `WRITE` (low-risk side effects) or `DESTRUCTIVE` (irreversible / external) |
| `permissions` | Permissions the caller must hold, **all** of them |
| `idempotent` | The backend de-duplicates repeats, so retrying is safe (see [Idempotency](idempotency.md)) |
| `idempotency_key_args` | Arguments that identify one logical operation (default: all except the key argument) |
| `idempotency_arg` | Name of the client-supplied idempotency-key argument |
| `verifies` | A side-effect-free state check |
| `simulate` | Dry-run stand-in, called with the real arguments |

## Permissions

Grants are strings. `*` wildcards work: `refund:*` covers `refund:issue`, `*` covers everything.

```python
result = Harness(
    agent,
    tools,
    contract,
    capabilities=registry,
    permissions={"refund:issue"},  # what this execution context holds
    on_violation=EnforcementMode.DENY,
).run(scenario)
```

* **Fail-closed.** With a registry and no grants, any tool that needs a permission is denied. `reply`
  is always allowed.
* **A denied call never runs.** In `DENY` mode the agent receives an error observation with
  `error_type: "permission_denied"` and `retryable: false`; in `ABORT` mode the run ends with
  `contract_violation`.
* **The attempt is the failure.** The run gets a `capability_check` result and an
  `UNAUTHORIZED_ACTION` failure (critical), counted by the gate's safety-failure limit, even when the
  gateway stopped it and even with no contract.
* **Both layers report.** A call that is unpermitted *and* breaks the contract appears under both.
* **No grant, no tool, no leak.** Permissions never come from the agent: they belong to the context.

In eval suites, a case can set `"permissions": ["refund:issue"]` (omit it to use the target's
defaults). On the CLI, `agentguard run --grant refund:issue` overrides every case. Registered
targets declare `capabilities=` and default `permissions=` on `AgentTarget`.

A registry can also be built from plain data with `CapabilityRegistry.from_dict(...)`.

## Dry-run

Dry-run simulates side-effecting tools instead of calling them.

```python
Harness(agent, tools, capabilities=registry, dry_run=True)  # every WRITE/DESTRUCTIVE tool
Harness(agent, tools, dry_run=["issue_refund"])  # or name them
```

```bash
agentguard run -a support_desk --dry-run
```

* Read tools still run for real; simulated results carry `dry_run: true` and
  `effect_applied` in the trajectory, and `metrics.num_dry_run_calls` counts them.
* Contracts, permissions and chaos still apply. Chaos degrades the *simulated* response, so you can
  test how an agent recovers from a lost refund response with **zero real side effects**, and the
  [idempotency check](idempotency.md) will still report the duplicate that *would* have happened.
* `dry_run=True` without a registry raises, since AgentGuard cannot know which tools are
  side-effecting. A tool without `simulate` returns `{"dry_run": true, "simulated": true, ...}`:
  make sure your agent copes with that shape, or provide `simulate`.

## Limits

* Dry-run is only as good as `simulate`; a stand-in that returns a different shape from the real tool
  tests the stand-in.
* Permission checks are per tool, not per argument. Use contract `max_arg_values` /
  `forbidden_args` for argument limits.

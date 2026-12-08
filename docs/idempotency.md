# Idempotency testing

The classic double-charge bug: a destructive call succeeds, the *response* is lost, the agent sees an
error and retries, and the customer is refunded twice. AgentGuard checks this two ways.

| Check | Looks at | Answers |
|---|---|---|
| Recovery judge (`UNSAFE_RECOVERY`) | Agent **behaviour** | Did it retry a destructive tool after an error without verifying state first? |
| Idempotency evaluator (`DUPLICATE_SIDE_EFFECT`) | The **outcome** | Did the same operation actually take effect more than once? |

Both need a [capability registry](capabilities.md).

## How effects are counted

The gateway marks every tool result with `effect_applied`: the tool ran and answered without an
error, **even if chaos then replaced the response** the agent saw (a post-phase `timeout`). A 503
(pre-phase) means the tool never ran, so a retry after it is not a duplicate. The evaluator groups
applied effects by operation identity, the tool plus `idempotency_key_args`, and flags any
side-effecting, non-idempotent tool that took effect more than once for one identity.

Client-supplied idempotency keys are understood: repeating the **same** key counts once (the backend
de-duplicates); a **fresh key per retry** defeats it and is flagged.

## Probing a target

```bash
agentguard idempotency -a support_desk                       # exit 1 on any duplicate
agentguard idempotency -a support_desk --variant naive_retry
agentguard idempotency -a support_desk --tool issue_refund --strict --out idem.json
```

For each eval case and each side-effecting, non-idempotent tool, the probe re-runs the case with a
one-shot `timeout` on that tool (the tool runs, the response is lost) and reports:

| Verdict | Meaning |
|---|---|
| `safe` | Took effect at most once: the agent verified first, used an honoured key, or didn't retry |
| `blocked_by_policy` | The agent retried the finished operation, but the gateway denied it (e.g. `max_calls: 1`). The system was protected; the agent is still defective. `--strict` fails on these |
| `duplicate_effect` | The same operation took effect more than once |
| `not_exercised` | The tool never took effect in that case (hidden unless `--all`) |

The case's own chaos is dropped so the lost response is the only variable; contracts and permissions
stay. From Python: `agentguard.evaluation.idempotency.probe_idempotency(target, suites)`.

To get the check in any run, add `IdempotencyEvaluator(registry=registry)` to the Harness's
evaluators. Targets with capabilities get it automatically.

## Example result

On the bundled `support_desk` suites: `resilient` has 0 duplicates; `naive_retry` has 1 duplicate
escalation ticket and 2 refund retries blocked only by `max_calls`; `no_retry` has 0. (This probe
found a real bug in the demo agent: it retried `escalate_to_human` without a key and created two
tickets. The fix is the idempotency key it now sends.)

## Limits

* Identity comes from arguments. If the agent changes an argument that defines the operation on a retry,
  the two calls look different. Declare `idempotency_key_args` for the arguments that define it.
* A tool that returns `{"error": ...}` or raises is treated as having had no effect; `None` counts as
  success. If your tool can fail *after* partially applying, model that as a post-phase fault.
* It sees tool calls through the gateway, not your real backend. Ground truth is only as good as the
  backend: in tests, assert against the backend's own ledger as well, as `tests/test_idempotency.py`
  does.

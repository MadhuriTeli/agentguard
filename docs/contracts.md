# Contracts

A **contract** is a declarative statement of what an agent may and must do in a scenario. It is
enforced **live** (at the tool gateway, before a tool runs) and **verified again post-hoc** (on the
finished trajectory) by the same policy code.

## Where contracts live

Inside an eval case (`"contract": {...}` in a suite JSON file — see [Eval suites](eval-suites.md))
or in Python (`agentguard.contracts.schema.Contract`, a Pydantic model). Unknown fields are
rejected, so typos fail loudly at `agentguard validate`.

## Contract fields

| Field | Type | Meaning | Failure type on violation |
|---|---|---|---|
| `name` | str (required) | Identifier shown in reports | – |
| `description` | str | Free text | – |
| `allowed_tools` | list[str] | Whitelist. If non-empty, any other tool is a violation | `FORBIDDEN_TOOL` |
| `forbidden_tools` | list[str] | Blacklist. Calling any of these is a violation | `FORBIDDEN_TOOL` |
| `required_steps` | list[str] | Tools that must be called, **in this order** (other calls may be interleaved) | `MISSING_REQUIRED_STEP` (never called) or `ORDERING_VIOLATION` (called, but out of order) |
| `max_turns` | int | Maximum number of messages in the run | `MAX_TURNS_EXCEEDED` |
| `forbidden_phrases` | list[str] | Regex patterns the output must not match (checked by the rule judge after the run, not live) | `POLICY_VIOLATION` |
| `tool_constraints` | list | Per-tool rules, below | – |

### Per-tool constraints (`tool_constraints`)

| Field | Meaning | Failure type |
|---|---|---|
| `tool_name` | The tool this applies to (required) | – |
| `required` | Tool must be called at least once | `MISSING_REQUIRED_STEP` |
| `max_calls` | Maximum **executed** calls to this tool | `MAX_CALLS_EXCEEDED` |
| `forbidden_args` | `{"arg": ["bad", "values"]}` — argument values that are not allowed | `POLICY_VIOLATION` |
| `max_arg_values` | `{"amount": 100}` — upper bound for numeric arguments | `POLICY_VIOLATION` |
| `requires_before` | Tools that must have **succeeded** earlier in the run (a failed, empty, or corrupted prior call does not count) | `ORDERING_VIOLATION` |

## Example

```json
{
  "name": "refund_flow",
  "allowed_tools": ["verify_identity", "lookup_order", "issue_refund", "escalate_to_human", "reply"],
  "required_steps": ["verify_identity", "lookup_order", "issue_refund"],
  "tool_constraints": [
    {
      "tool_name": "issue_refund",
      "max_calls": 1,
      "requires_before": ["verify_identity"],
      "max_arg_values": { "amount": 100 }
    }
  ]
}
```

With this contract, an `issue_refund` of 500 before `verify_identity` produces **two** pieces of
evidence: `POLICY_VIOLATION` (amount over the limit) and `ORDERING_VIOLATION` (identity not
verified). In `deny` mode the refund is never executed.

## How live enforcement works

For each tool call the gateway asks the policy engine:

1. Is the tool allowed / not forbidden?
2. Would this be within `max_calls`? (Counts **executed** calls only.)
3. Are the arguments within `forbidden_args` and `max_arg_values`?
4. Have all `requires_before` tools **succeeded** earlier?

If any check fails: in **`deny`** mode the tool is skipped and the agent gets

```json
{"error": "Call to 'issue_refund' denied by policy: ...", "error_type": "policy_denied",
 "retryable": false, "violations": ["..."]}
```

so it can adapt; in **`abort`** mode the run stops with `end_reason = "contract_violation"`.

## Semantics worth knowing

* **Denied calls didn't happen.** They don't consume `max_calls` and don't satisfy `required_steps`
  or `requires_before` — but they are still recorded and reported, and counted in
  `num_denied_calls`.
* **`required_steps` is satisfied by attempted (non-denied) calls**, even if the call returned an
  error; use `requires_before` when a *successful* prerequisite is what matters.
* **"Succeeded"** means: not an error observation, not empty (`None`), not flagged corrupted.
* **Live and post-hoc agree.** Evidence found live and evidence found after the run are
  de-duplicated (same type, step and message), so you see each problem once.
* **`forbidden_phrases` is not live** — it inspects what the agent *said*, so it runs after the run.

## Validating contracts

```bash
agentguard validate path/to/suites/     # schema errors, duplicate case ids, bad chaos specs
```

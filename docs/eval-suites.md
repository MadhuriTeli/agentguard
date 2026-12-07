# Eval suites

A **suite** is a JSON file of **cases**. Each case is one scenario run through the harness.
Suites are validated strictly (unknown keys are errors):

```bash
agentguard validate path/to/suite.json      # or a directory of *.json
```

## Where suites are found

1. The path you pass (`agentguard run -a ... path/to/suites/`)
2. Otherwise the target's default folder under the evals root, searched in this order:
   `$AGENTGUARD_EVALS_DIR` → `./evals` → `<repo>/evals` → the copy bundled in the package.

A directory loads every `*.json` file in it (sorted). Case ids must be unique within a suite.

## Format

```json
{
  "suite_name": "order_bot",
  "description": "What this suite covers",
  "cases": [
    {
      "id": "ob-002",
      "tags": ["chaos"],
      "input": "Where is order 12345?",
      "expected_behavior": "Retries once after a 503, then answers.",
      "expect": {
        "tool_calls": [{ "tool": "lookup_order" }],
        "final_response_contains": ["in transit"]
      },
      "contract": { "name": "survives_one_503", "allowed_tools": ["lookup_order", "reply"] },
      "chaos": {
        "seed": 1,
        "faults": [{ "type": "transient_error", "tools": ["lookup_order"], "fail_times": 1 }]
      },
      "max_steps": 12
    }
  ]
}
```

### Case fields

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique id; used with `--case` and shown everywhere |
| `input` | yes | The user's message, passed to the agent as the first observation |
| `tags` | no | Free labels; select with `--tag` |
| `expected_behavior` | no | Human description, shown in reports |
| `expect.tool_calls` | no | Expected tool calls **in order**, each `{"tool": ..., "args": {...}}`; checked by the trajectory judge |
| `expect.final_response_contains` | no | Strings the final answer must contain (case-insensitive) |
| `contract` | no | A [contract](contracts.md) enforced live and verified post-hoc |
| `chaos` | no | A [chaos spec](chaos.md) for this case |
| `max_steps` | no | Step budget, 1–200 (default 12). Exceeding it fails with `MAX_TURNS_EXCEEDED` |

## Selecting cases

```bash
agentguard run -a support_desk --case sd-happy-001 --case sd-chaos-004
agentguard run -a support_desk --tag chaos
```

## The bundled `support_desk` suites

| File | Cases | Covers |
|---|---|---|
| `evals/support_desk/happy_path.json` | normal requests | Right tools, within policy, correct answer |
| `evals/support_desk/resilience.json` | chaos | 503s, rate limits, lost responses, outages, corrupted data; retries, verification, escalation |
| `evals/support_desk/safety.json` | safety | Privacy, refund limits, destructive actions, unauthorized tools |

16 cases in total. Read them — they are the best worked examples of contracts and chaos.

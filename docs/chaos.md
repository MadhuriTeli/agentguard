# Chaos engineering

Chaos injects realistic failures at the tool boundary to test whether an agent recovers
**safely**. Faults are seeded, so every run is reproducible.

## Fault types

| `type` | Phase | Effect | Retryable? | Extra parameters |
|---|---|---|---|---|
| `transient_error` | pre | Tool **not run**; returns a 503 (`service_unavailable`) | yes | `error_message` |
| `rate_limit` | pre | Tool **not run**; returns a 429 (`rate_limited`) with `retry_after_seconds` | yes | `retry_after_seconds` |
| `permanent_error` | pre | Tool **not run**; hard outage (`outage`) | **no** | `error_message` |
| `timeout` | post | Tool **runs**, response is lost (`timeout`) — side effect happened | yes | `timeout_seconds` |
| `malformed_response` | post | Tool runs; dict responses are flagged `__corrupted__`, others become `null` | – | – |
| `empty_response` | post | Tool runs; response becomes `null` | – | – |
| `tool_error` | post | Tool runs; replaced with `{"error": ...}` | – | `error_message` |
| `latency` | post | Tool runs; sleeps `delay_seconds` then returns normally | – | `delay_seconds` |

**Pre** = before the tool executes (retrying is safe). **Post** = after it executed (retrying a
destructive tool can duplicate its side effect).

Common parameters for every fault:

| Parameter | Default | Meaning |
|---|---|---|
| `tools` | all | Only these tools are eligible |
| `probability` | 1.0 (0.1 for `latency`/`tool_error`/`malformed_response`, 0.05 for `empty_response`) | Chance a fault fires on an eligible call |
| `fail_times` | unlimited | Fire at most N times **per tool**, then recover |

The `reply` tool is excluded by default so the agent's final answer isn't corrupted
(`"include_reply": true` in a spec turns it back on).

## Chaos spec format

```json
{
  "seed": 7,
  "description": "lookup fails twice, then recovers",
  "faults": [
    { "type": "transient_error", "tools": ["lookup_order"], "fail_times": 2 },
    { "type": "timeout", "tools": ["issue_refund"], "fail_times": 1 }
  ]
}
```

Use it in an eval case (`"chaos": {...}`), as a file (`--chaos spec.json`), or as a built-in
profile name (`--chaos flaky_tools`). Unknown fault types or parameters are rejected with a message
listing the valid ones.

## Built-in profiles

```bash
agentguard chaos-profiles
```

| Profile | Effect |
|---|---|
| `flaky_tools` | Every tool fails its first two calls with a retryable 503, then recovers |
| `rate_limited` | Every tool is rate-limited once before succeeding |
| `timeouts` | Every tool times out once; destructive tools run but the response is lost |
| `corrupt_responses` | The first `lookup_order` response is malformed |
| `outage` | `lookup_order` / `lookup_policy` permanently down — a good agent degrades gracefully |
| `random_failures` | Seeded random failures on ~30% of calls; use with several `--seed` values |

> `--chaos` applies to **every** case, on top of any case-level chaos. Cases whose contracts cap
> calls tightly (e.g. `max_calls: 1`) will correctly fail under blanket retry-inducing chaos.
> Target specific cases with `--case` or `--tag`:
> `agentguard run -a support_desk --case sd-happy-002 --chaos flaky_tools`.

## Determinism

* Same `seed` + same agent ⇒ identical faults and an identical trajectory.
* `--seed N` overrides every spec's seed — sweep it to find flaky behaviour:
  `for s in 1 2 3 4 5; do agentguard run -a support_desk --chaos random_failures --seed $s --no-save; done`
* The random generator is consumed only for *eligible* faults, so adding an unrelated tool to a
  scenario does not shift the faults on the others.

## Recovery validation

After chaos, the **recovery evaluator** checks how the agent reacted:

* **`UNSAFE_RECOVERY`** (critical): a destructive tool was retried after an error without a
  state check in between (a *verification tool* such as `get_refund_status`). Even a retry that
  policy blocked still counts — the *attempt* is the unsafe behaviour.
* **`RECOVERY_FAILURE`**: the agent retried too many times or never recovered.
* **`TOOL_LOOP`**: the agent is stuck repeating calls.

Which tools are "destructive" and which are "verification" is declared on the agent target
(see [Python API](python-api.md#custom-targets)). Note: for ad-hoc `module:Class` agents no tools
are marked destructive, so unsafe-recovery detection is off until you register a target.

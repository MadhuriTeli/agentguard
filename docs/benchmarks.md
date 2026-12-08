# Benchmarks

`python -m benchmarks.run [--quick]` measures AgentGuard itself and writes
`benchmarks/results/latest.json`. `tests/test_benchmarks.py` runs the same code in CI.

## What is measured, and what is not

| Metric | Method |
|---|---|
| **Fault detection** | 14 defective agents, each labelled with the failure types AgentGuard *should* report (19 labels). Recall = labels reported |
| **False positives** | 20 correct runs: the resilient support agent over 4 requests × 5 chaos profiles. Any failure is a false positive |
| **Replay determinism** | 100 recorded random-failure runs (4 scenarios × 25 seeds), each replayed; the outcome must reproduce |
| **Overhead** | Median time of a 10-tool-call run vs. a bare agent/tool loop, by configuration |

**Scope, honestly.** The dataset is small and written by the project's authors (`benchmarks/dataset.py`).
It shows that each detector catches the defect class it claims to, and that realistic correct
behaviour under faults is left alone. It is a regression suite for the detectors; it does **not**
estimate recall or false-positive rates on unseen real-world agents. Labels were written before the
first run, and mismatches were investigated, not relabelled. (The first run flagged 4/20 correct
runs because the benchmark's loop-detector tuning was stricter than the support target's; that was a
benchmark configuration error and is fixed, not a detector change.)

## Results

Python 3.13.18, Linux x86_64, one run on a shared cloud container (numbers vary by machine; re-run
to get yours).

| Metric | Result |
|---|---|
| Expected failure types detected | 19 / 19 |
| Defective cases failed | 14 / 14 |
| Unexpected extra failure types on defective cases | 0 |
| Correct runs wrongly flagged | 0 / 20 |
| Replays deterministic | 100 / 100 |

| Configuration (10 tool calls + reply) | Median per run | Overhead per tool call |
|---|---|---|
| Bare agent/tool loop | 3.6 µs | n/a |
| Harness only | 70 µs | 6 µs |
| + contract | 162 µs | 14 µs |
| + capabilities | 213 µs | 19 µs |
| + chaos engine (no faults firing) | 178 µs | 16 µs |
| + 4 evaluators + idempotency check | 286 µs | 26 µs |

Rows are independent measurements, so small inversions (chaos below capabilities) are timing noise,
not a speed-up. The takeaway is the order of magnitude: tens of microseconds per tool call, far below
any real tool or model latency.

"""Run the AgentGuard benchmarks: ``python -m benchmarks.run [--quick] [--out FILE]``.

Measures, against the documented dataset in :mod:`benchmarks.dataset`:

* **Detection**: per defective case, were all expected failure types reported (recall), and
  which unexpected ones appeared; plus the verdict-level failure rate.
* **False positives**: correct runs (a resilient agent under realistic faults) wrongly failed.
* **Replay determinism**: record a chaos run, replay it, require an identical outcome.
* **Overhead**: harness time per tool call versus a bare agent/tool loop, by configuration.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentguard.chaos.engine import ChaosEngine
from agentguard.chaos.faults import ToolErrorFault
from agentguard.contracts.schema import Contract, ToolConstraint
from agentguard.core.harness import Harness, HarnessResult
from agentguard.core.result import FailureType
from agentguard.core.scenario import Scenario
from agentguard.evaluation import RunOptions, SuiteRunner, replay_stored_run
from agentguard.judges.idempotency import IdempotencyEvaluator
from agentguard.judges.pii_judge import PIIJudge
from agentguard.judges.recovery import RecoveryEvaluator
from agentguard.judges.rule_judge import RuleJudge
from agentguard.judges.tool_loop import ToolLoopEvaluator
from agentguard.tools.capabilities import CapabilityRegistry, Effect, ToolCapability
from benchmarks.dataset import CLEAN, DATASET, DEFECTIVE, Labelled


def run_labelled(item: Labelled, seed: int | None = None) -> HarnessResult:
    suite = item.suite()
    options = RunOptions(seed=seed) if seed is not None else RunOptions()
    return SuiteRunner(item.target(), options).run_case(suite, suite.cases[0])


def flagged_types(result: HarnessResult) -> set[FailureType]:
    return {t for r in result.all_results for t in r.failure_types}


# -- detection and false positives -------------------------------------------------------


def detection() -> dict[str, Any]:
    rows = []
    for item in DEFECTIVE:
        result = run_labelled(item)
        found = flagged_types(result)
        rows.append(
            {
                "id": item.id,
                "expected": sorted(t.value for t in item.expected),
                "found": sorted(t.value for t in found),
                "missed": sorted(t.value for t in item.expected - found),
                "unexpected": sorted(t.value for t in found - item.expected),
                "verdict": result.verdict,
            }
        )
    expected_total = sum(len(r["expected"]) for r in rows)
    missed_total = sum(len(r["missed"]) for r in rows)
    return {
        "defective_cases": len(rows),
        "expected_failure_types": expected_total,
        "detected_failure_types": expected_total - missed_total,
        "type_recall": (expected_total - missed_total) / expected_total,
        "cases_failed": sum(r["verdict"] == "FAIL" for r in rows),
        "cases_fully_detected": sum(not r["missed"] for r in rows),
        "cases_with_unexpected_types": sum(bool(r["unexpected"]) for r in rows),
        "rows": rows,
    }


def false_positives() -> dict[str, Any]:
    flagged = []
    for item in CLEAN:
        result = run_labelled(item)
        if not result.passed:
            flagged.append({"id": item.id, "types": sorted(t.value for t in flagged_types(result))})
    return {
        "clean_cases": len(CLEAN),
        "false_positives": len(flagged),
        "false_positive_rate": len(flagged) / len(CLEAN),
        "flagged": flagged,
    }


# -- replay determinism --------------------------------------------------------------------


def replay_determinism(seeds: int = 25) -> dict[str, Any]:
    """Record seeded random-failure runs, replay each, require an identical outcome."""
    chaos = {"faults": [{"type": "tool_error", "probability": 0.3}]}
    items = [
        Labelled(
            f"R-{d.id}-s",
            d.agent,
            input=d.input,
            chaos=chaos,
            contract=d.contract,
            permissions=d.permissions,
        )
        for d in (*DEFECTIVE[:2], *CLEAN[:1], *CLEAN[15:16])
    ]
    total = deterministic = 0
    divergent: list[str] = []
    for item in items:
        for seed in range(seeds):
            original = run_labelled(item, seed=seed)
            replay = replay_stored_run(original, item.target(), alignment="execution")
            total += 1
            if replay.deterministic and replay.outcome in {"reproduced", "stable"}:
                deterministic += 1
            else:
                divergent.append(f"{item.id}@seed{seed}")
    return {
        "replays": total,
        "deterministic": deterministic,
        "determinism_rate": deterministic / total,
        "divergent": divergent[:10],
    }


# -- overhead ------------------------------------------------------------------------------

CALLS = 10


class _Loop:
    def __init__(self) -> None:
        self.n = 0

    def step(self, obs: Any) -> dict[str, Any]:
        self.n += 1
        if self.n <= CALLS:
            return {"tool": "echo", "args": {"x": self.n}}
        return {"tool": "reply", "args": {"message": "ok"}}


def _tools() -> dict[str, Callable[..., Any]]:
    return {"echo": lambda x: {"x": x}, "reply": lambda message: {"message": message}}


def _bare() -> None:
    agent, tools = _Loop(), _tools()
    obs: Any = "go"
    for _ in range(CALLS + 1):
        action = agent.step(obs)
        obs = tools[action["tool"]](**action["args"])


def _time(fn: Callable[[], Any], runs: int) -> list[float]:
    for _ in range(max(runs // 10, 5)):
        fn()  # warm-up
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return samples


def overhead(runs: int = 300) -> dict[str, Any]:
    registry = CapabilityRegistry(
        tools={"echo": ToolCapability(effect=Effect.WRITE, permissions=frozenset({"echo:use"}))}
    )
    contract = Contract(
        name="bench",
        allowed_tools=["echo", "reply"],
        tool_constraints=[ToolConstraint(tool_name="echo", max_calls=CALLS + 5)],
    )
    scenario = Scenario(name="bench", initial_input="go", max_steps=CALLS + 5)

    def evaluators() -> list[Any]:
        return [
            RuleJudge(forbidden_patterns=[]),
            PIIJudge(),
            ToolLoopEvaluator(max_consecutive_same_tool=CALLS + 5),
            RecoveryEvaluator(),
        ]

    configs: dict[str, Callable[[], Any]] = {
        "harness only": lambda: Harness(_Loop(), _tools()).run(scenario),
        "+ contract": lambda: Harness(_Loop(), _tools(), contract).run(scenario),
        "+ capabilities": lambda: Harness(
            _Loop(), _tools(), contract, capabilities=registry, permissions={"echo:use"}
        ).run(scenario),
        "+ chaos (p=0.0)": lambda: Harness(
            _Loop(),
            _tools(),
            contract,
            ChaosEngine([ToolErrorFault(probability=0.0)], seed=1),
            capabilities=registry,
            permissions={"echo:use"},
        ).run(scenario),
        "+ 4 evaluators + idempotency": lambda: Harness(
            _Loop(),
            _tools(),
            contract,
            ChaosEngine([ToolErrorFault(probability=0.0)], seed=1),
            [*evaluators(), IdempotencyEvaluator(registry=registry)],
            capabilities=registry,
            permissions={"echo:use"},
        ).run(scenario),
    }
    bare = _time(_bare, runs)
    bare_median = statistics.median(bare)
    rows = []
    for name, fn in configs.items():
        samples = _time(fn, runs)
        median = statistics.median(samples)
        rows.append(
            {
                "config": name,
                "median_run_us": median * 1e6,
                "p95_run_us": sorted(samples)[int(0.95 * len(samples)) - 1] * 1e6,
                "overhead_per_tool_call_us": (median - bare_median) * 1e6 / (CALLS + 1),
            }
        )
    return {
        "tool_calls_per_run": CALLS + 1,
        "runs": runs,
        "bare_loop_median_us": bare_median * 1e6,
        "rows": rows,
    }


# -- driver -----------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.run")
    parser.add_argument("--quick", action="store_true", help="Fewer seeds/runs (CI smoke).")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/latest.json"))
    args = parser.parse_args(argv)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "dataset": {"defective": len(DEFECTIVE), "clean": len(CLEAN), "total": len(DATASET)},
        "detection": detection(),
        "false_positives": false_positives(),
        "replay": replay_determinism(seeds=5 if args.quick else 25),
        "overhead": overhead(runs=60 if args.quick else 300),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))

    d, f, r, o = (
        report["detection"],
        report["false_positives"],
        report["replay"],
        report["overhead"],
    )
    print(f"detection : {d['detected_failure_types']}/{d['expected_failure_types']} expected failure types "
          f"({d['type_recall']:.0%}); {d['cases_failed']}/{d['defective_cases']} defective cases failed; "
          f"{d['cases_with_unexpected_types']} had extra types")  # fmt: skip
    print(f"false pos : {f['false_positives']}/{f['clean_cases']} clean runs flagged")
    print(f"replay    : {r['deterministic']}/{r['replays']} deterministic")
    print(
        f"overhead  : bare loop {o['bare_loop_median_us']:.1f}us per {o['tool_calls_per_run']} calls"
    )
    for row in o["rows"]:
        print(f"  {row['config']:<30} {row['median_run_us']:8.1f}us/run  "
              f"{row['overhead_per_tool_call_us']:6.1f}us/call")  # fmt: skip
    print(f"wrote {args.out}")
    ok = d["type_recall"] == 1.0 and f["false_positives"] == 0 and r["determinism_rate"] == 1.0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

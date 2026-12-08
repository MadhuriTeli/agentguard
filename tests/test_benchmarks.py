"""The benchmark dataset doubles as a regression suite for the detectors."""

from __future__ import annotations

from benchmarks import run as bench
from benchmarks.dataset import CLEAN, DEFECTIVE


def test_every_labelled_defect_is_detected_with_exactly_the_expected_types() -> None:
    report = bench.detection()
    assert report["defective_cases"] == len(DEFECTIVE) >= 14
    misses = [r for r in report["rows"] if r["missed"]]
    extras = [r for r in report["rows"] if r["unexpected"]]
    assert not misses, misses
    assert not extras, extras
    assert report["cases_failed"] == report["defective_cases"]


def test_no_correct_run_is_flagged() -> None:
    report = bench.false_positives()
    assert report["clean_cases"] == len(CLEAN) >= 20
    assert report["false_positives"] == 0, report["flagged"]


def test_replay_of_recorded_chaos_runs_is_deterministic() -> None:
    report = bench.replay_determinism(seeds=3)
    assert report["determinism_rate"] == 1.0, report["divergent"]


def test_overhead_is_measured_and_stays_small() -> None:
    report = bench.overhead(runs=20)
    assert len(report["rows"]) == 5
    # A loose sanity bound (not a performance claim): well under a millisecond per tool call.
    assert all(r["overhead_per_tool_call_us"] < 1000 for r in report["rows"])

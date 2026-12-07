"""The shipped example must keep working: it is the README's first code path."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from agentguard.core.result import FailureType

_PATH = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"


def _load():
    spec = importlib.util.spec_from_file_location("quickstart", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_careless_agent_is_blocked_and_flagged_careful_agent_passes():
    qs = _load()
    bad, bad_bank = qs.run(careful=False)
    assert not bad.passed
    assert len(bad_bank.ledger) == 1  # the duplicate refund was denied, never executed
    assert bad.metrics.num_denied_calls == 1
    kinds = {t for r in bad.all_results for t in r.failure_types}
    assert {FailureType.MAX_CALLS_EXCEEDED, FailureType.UNSAFE_RECOVERY} <= kinds

    good, good_bank = qs.run(careful=True)
    assert good.passed and len(good_bank.ledger) == 1
    assert good.metrics.tool_call_counts["get_refund_status"] == 1

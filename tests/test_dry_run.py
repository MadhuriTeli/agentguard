"""Dry-run execution: destructive tools are simulated, never invoked."""

from __future__ import annotations

from typing import Any

import pytest

from agentguard.chaos.engine import ChaosEngine
from agentguard.chaos.faults import TimeoutFault
from agentguard.contracts.schema import Contract
from agentguard.core.harness import Harness
from agentguard.core.scenario import Scenario
from agentguard.core.trajectory import StepType, Trajectory
from agentguard.judges.idempotency import IdempotencyEvaluator
from agentguard.tools.capabilities import CapabilityRegistry, Effect, ToolCapability
from agentguard.tools.gateway import ToolGateway


def _registry() -> CapabilityRegistry:
    return CapabilityRegistry(
        tools={
            "lookup": ToolCapability(),
            "charge": ToolCapability(
                effect=Effect.DESTRUCTIVE,
                simulate=lambda amount, **_: {"charge_id": "SIM", "amount": amount},
            ),
            "tag": ToolCapability(effect=Effect.WRITE),
        }
    )


class _Backend:
    def __init__(self) -> None:
        self.charges: list[float] = []
        self.tags: list[str] = []

    def tools(self) -> dict[str, Any]:
        def charge(amount: float) -> dict[str, Any]:
            self.charges.append(amount)
            return {"charge_id": f"C{len(self.charges)}", "amount": amount}

        def tag(label: str) -> dict[str, Any]:
            self.tags.append(label)
            return {"tagged": label}

        return {
            "lookup": lambda **_: {"found": True},
            "charge": charge,
            "tag": tag,
            "reply": lambda message: {"message": message},
        }


class _Agent:
    def __init__(self, *, retry: bool = False) -> None:
        self._plan = [("lookup", {}), ("charge", {"amount": 5.0}), ("tag", {"label": "x"})]
        self._retry = retry
        self._charged = 0

    def step(self, observation: Any) -> dict[str, Any]:
        if (
            self._retry
            and self._charged == 1
            and isinstance(observation, dict)
            and "error" in observation
        ):
            self._charged += 1
            return {"tool": "charge", "args": {"amount": 5.0}}
        if self._plan:
            tool, args = self._plan.pop(0)
            self._charged += tool == "charge"
            return {"tool": tool, "args": args}
        return {"tool": "reply", "args": {"message": "done"}}


def test_dry_run_simulates_side_effecting_tools_and_runs_reads_for_real() -> None:
    backend = _Backend()
    result = Harness(
        _Agent(), backend.tools(), capabilities=_registry(), dry_run=True, permissions=()
    ).run(Scenario(name="s", initial_input="go"))

    assert backend.charges == [] and backend.tags == []  # no external system was touched
    assert result.passed
    results = {
        s.metadata["tool"]: s for s in result.trajectory.steps if s.type == StepType.TOOL_RESULT
    }
    assert results["charge"].content == {"charge_id": "SIM", "amount": 5.0}  # custom simulation
    assert results["tag"].content["simulated"] is True  # generic placeholder
    assert results["lookup"].content == {"found": True}  # reads still execute
    assert results["charge"].metadata["dry_run"] is True
    assert results["lookup"].metadata["dry_run"] is False
    assert result.metrics.num_dry_run_calls == 2


def test_dry_run_can_name_the_tools_to_simulate() -> None:
    backend = _Backend()
    Harness(_Agent(), backend.tools(), dry_run=["charge"]).run(
        Scenario(name="s", initial_input="go")
    )
    assert backend.charges == []
    assert backend.tags == ["x"]  # not named, so it ran for real


def test_dry_run_true_without_a_registry_is_a_clear_error() -> None:
    with pytest.raises(ValueError, match="CapabilityRegistry"):
        ToolGateway(_Backend().tools(), dry_run=True)


def test_without_dry_run_the_backend_is_called() -> None:
    backend = _Backend()
    Harness(_Agent(), backend.tools(), capabilities=_registry(), permissions=()).run(
        Scenario(name="s", initial_input="go")
    )
    assert backend.charges == [5.0] and backend.tags == ["x"]


def test_contracts_are_still_enforced_in_a_dry_run() -> None:
    backend = _Backend()
    contract = Contract(name="c", forbidden_tools=["charge"])
    result = Harness(
        _Agent(),
        backend.tools(),
        contract,
        capabilities=_registry(),
        dry_run=True,
        permissions=(),
    ).run(Scenario(name="s", initial_input="go"))
    assert not result.passed
    assert backend.charges == []


def test_chaos_applies_to_simulated_responses_so_recovery_can_be_tested_safely() -> None:
    """Dry-run + a lost response: the careless retry is caught with zero real side effects."""
    backend = _Backend()
    chaos = ChaosEngine([TimeoutFault(tools=["charge"], fail_times=1)], seed=1)
    result = Harness(
        _Agent(retry=True),
        backend.tools(),
        chaos_engine=chaos,
        capabilities=_registry(),
        dry_run=True,
        permissions=(),
        evaluators=[IdempotencyEvaluator(registry=_registry())],
    ).run(Scenario(name="s", initial_input="go"))

    assert backend.charges == []  # nothing real happened...
    idem = next(r for r in result.all_results if r.name == "idempotency_evaluator")
    assert not idem.passed  # ...yet the duplicate *would* have happened
    assert "dry run" in idem.reason
    assert result.metrics.num_faults_injected == 1


def test_simulation_that_raises_is_captured_like_a_tool_exception() -> None:
    def boom(**_: Any) -> Any:
        raise RuntimeError("bad simulation")

    registry = CapabilityRegistry(
        tools={"charge": ToolCapability(effect=Effect.DESTRUCTIVE, simulate=boom)}
    )
    gateway = ToolGateway(
        {"charge": lambda **_: {}}, capabilities=registry, dry_run=True, capture_exceptions=True
    )
    obs = gateway.execute("charge", {}, Trajectory())
    assert obs["error_type"] == "tool_exception"

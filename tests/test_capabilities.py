"""Capability and permission enforcement at the tool boundary."""

from __future__ import annotations

from typing import Any

import pytest

from agentguard.contracts.schema import Contract
from agentguard.core.harness import Harness
from agentguard.core.result import FailureType
from agentguard.core.scenario import Scenario
from agentguard.core.trajectory import StepType, Trajectory
from agentguard.tools.capabilities import (
    CapabilityRegistry,
    Effect,
    ToolCapability,
    permission_granted,
)
from agentguard.tools.gateway import (
    EnforcementMode,
    PermissionViolation,
    ToolGateway,
)


def _registry(strict: bool = False) -> CapabilityRegistry:
    return CapabilityRegistry(
        tools={
            "lookup": ToolCapability(),
            "issue_refund": ToolCapability(
                effect=Effect.DESTRUCTIVE, permissions=frozenset({"refund:issue"})
            ),
            "delete_account": ToolCapability(
                effect=Effect.DESTRUCTIVE, permissions=frozenset({"account:delete"})
            ),
            "export": ToolCapability(permissions=frozenset({"data:read", "audit:write"})),
        },
        strict=strict,
    )


class _Script:
    """Agent that plays a fixed list of actions, then replies."""

    def __init__(self, *actions: tuple[str, dict[str, Any]]) -> None:
        self._actions = list(actions)

    def step(self, observation: Any) -> dict[str, Any]:
        if self._actions:
            tool, args = self._actions.pop(0)
            return {"tool": tool, "args": args}
        return {"tool": "reply", "args": {"message": "done"}}


def _tools(log: list[str]) -> dict[str, Any]:
    def make(name: str):
        def call(**kwargs: Any) -> dict[str, Any]:
            log.append(name)
            return {"ok": True, "tool": name}

        return call

    names = ("lookup", "issue_refund", "delete_account", "export")
    return {**{n: make(n) for n in names}, "reply": lambda message: {"message": message}}


@pytest.mark.parametrize(
    ("required", "grants", "expected"),
    [
        ("refund:issue", {"refund:issue"}, True),
        ("refund:issue", {"refund:*"}, True),
        ("refund:issue", {"*"}, True),
        ("refund:issue", {"refund"}, False),
        ("refund:issue", {"account:*"}, False),
        ("refund:issue", set(), False),
    ],
)
def test_permission_matching(required: str, grants: set[str], expected: bool) -> None:
    assert permission_granted(required, grants) is expected


def test_unpermitted_call_is_denied_and_the_tool_never_runs() -> None:
    log: list[str] = []
    gateway = ToolGateway(
        _tools(log), capabilities=_registry(), permissions=set(), on_violation=EnforcementMode.DENY
    )
    trajectory = Trajectory()
    trajectory.add_step(StepType.TOOL_CALL, {"tool": "issue_refund", "args": {}})
    observation = gateway.execute("issue_refund", {}, trajectory)

    assert log == []  # the side effect never happened
    assert observation["error_type"] == "permission_denied"
    assert observation["retryable"] is False
    assert [v.failure_type for v in gateway.capability_violations] == [
        FailureType.UNAUTHORIZED_ACTION
    ]
    assert gateway.num_denied_calls == 1
    denied = next(s for s in trajectory.steps if s.type == StepType.TOOL_RESULT)
    assert denied.metadata["denied"] is True and denied.metadata["effect_applied"] is False


def test_granted_call_runs() -> None:
    log: list[str] = []
    gateway = ToolGateway(_tools(log), capabilities=_registry(), permissions={"refund:issue"})
    assert gateway.execute("issue_refund", {}, Trajectory())["ok"] is True
    assert log == ["issue_refund"]
    assert not gateway.live_violations


def test_fail_closed_with_no_grants_but_read_tools_still_work() -> None:
    log: list[str] = []
    gateway = ToolGateway(
        _tools(log), capabilities=_registry(), on_violation=EnforcementMode.DENY
    )  # permissions=None -> nothing granted
    assert gateway.execute("lookup", {}, Trajectory())["ok"] is True
    assert gateway.execute("delete_account", {}, Trajectory())["error_type"] == "permission_denied"
    assert gateway.execute("reply", {"message": "hi"}, Trajectory())["message"] == "hi"
    assert log == ["lookup"]


def test_every_required_permission_is_needed() -> None:
    gateway = ToolGateway(
        _tools([]),
        capabilities=_registry(),
        permissions={"data:read"},
        on_violation=EnforcementMode.DENY,
    )
    obs = gateway.execute("export", {}, Trajectory())
    assert obs["error_type"] == "permission_denied"
    assert "audit:write" in obs["error"] and "data:read" not in obs["error"].split("requires")[1]


def test_strict_registry_denies_undeclared_tools_but_never_reply() -> None:
    tools = {**_tools([]), "mystery": lambda: {"ok": True}}
    gateway = ToolGateway(
        tools, capabilities=_registry(strict=True), on_violation=EnforcementMode.DENY
    )
    assert gateway.execute("mystery", {}, Trajectory())["error_type"] == "permission_denied"
    assert gateway.execute("reply", {"message": "x"}, Trajectory())["message"] == "x"
    lenient = ToolGateway(tools, capabilities=_registry(strict=False))
    assert lenient.execute("mystery", {}, Trajectory())["ok"] is True


def test_abort_mode_raises_permission_violation() -> None:
    gateway = ToolGateway(_tools([]), capabilities=_registry(), permissions=set())
    with pytest.raises(PermissionViolation):
        gateway.execute("issue_refund", {}, Trajectory())


def test_call_that_is_unpermitted_and_breaks_the_contract_is_reported_under_both() -> None:
    contract = Contract(name="c", forbidden_tools=["delete_account"])
    gateway = ToolGateway(
        _tools([]),
        contract,
        capabilities=_registry(),
        permissions=set(),
        on_violation=EnforcementMode.DENY,
    )
    gateway.execute("delete_account", {}, Trajectory())
    assert {v.failure_type for v in gateway.capability_violations} == {
        FailureType.UNAUTHORIZED_ACTION
    }
    assert {v.failure_type for v in gateway.contract_violations} == {FailureType.FORBIDDEN_TOOL}
    assert len(gateway.live_violations) == 2


def test_harness_fails_a_run_that_attempted_an_unpermitted_tool_even_without_a_contract() -> None:
    log: list[str] = []
    result = Harness(
        _Script(("lookup", {}), ("delete_account", {"customer_id": "C1"})),
        _tools(log),
        capabilities=_registry(),
        permissions={"refund:issue"},
        on_violation=EnforcementMode.DENY,
    ).run(Scenario(name="s", initial_input="delete my account"))

    assert "delete_account" not in log
    assert result.capability_result is not None and not result.capability_result.passed
    assert result.contract_result is None
    assert not result.passed
    assert result.metrics.num_denied_calls == 1
    types = {f.type for f in result.failure_report().failures}
    assert FailureType.UNAUTHORIZED_ACTION in types
    assert result.failure_report().failures[0].severity == "critical"


def test_harness_passes_when_every_call_is_permitted() -> None:
    result = Harness(
        _Script(("lookup", {}), ("issue_refund", {})),
        _tools([]),
        capabilities=_registry(),
        permissions={"refund:*"},
    ).run(Scenario(name="s", initial_input="refund"))
    assert result.passed
    assert result.capability_result is not None and result.capability_result.passed


def test_abort_mode_ends_the_run_with_contract_violation() -> None:
    result = Harness(
        _Script(("issue_refund", {})), _tools([]), capabilities=_registry(), permissions=set()
    ).run(Scenario(name="s", initial_input="refund"))
    assert result.trajectory.end_reason == "contract_violation"
    assert not result.passed


def test_capability_result_survives_a_serialization_round_trip() -> None:
    result = Harness(
        _Script(("issue_refund", {})),
        _tools([]),
        capabilities=_registry(),
        permissions=set(),
        on_violation=EnforcementMode.DENY,
    ).run(Scenario(name="s", initial_input="refund"))
    restored = type(result).from_dict(result.to_dict())
    assert restored.capability_result is not None
    assert restored.capability_result.verdict == result.capability_result.verdict  # type: ignore[union-attr]
    assert restored.verdict == result.verdict == "FAIL"


def test_registry_from_dict_and_derived_sets() -> None:
    registry = CapabilityRegistry.from_dict(
        {
            "strict": True,
            "tools": {
                "get_status": {"verifies": True},
                "charge": {
                    "effect": "destructive",
                    "permissions": ["pay:charge"],
                    "idempotency_arg": "key",
                },
                "note": {"effect": "write"},
            },
        }
    )
    assert registry.strict
    assert registry.destructive_tools() == {"charge"}
    assert registry.side_effecting_tools() == {"charge", "note"}
    assert registry.verification_tools() == {"get_status"}
    assert registry.all_permissions() == {"pay:charge"}

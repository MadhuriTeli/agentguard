"""A real LangGraph agent running under the AgentGuard harness.

LangGraph's own tools node never executes here; every tool call goes through the gateway, so
permissions, contracts, dry-run, chaos, replay and the idempotency check all apply.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_core")

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agentguard.adapters.langgraph import LangGraphAdapter, tools_from_langchain
from agentguard.chaos.engine import ChaosEngine
from agentguard.chaos.faults import TimeoutFault, TransientErrorFault
from agentguard.contracts.schema import Contract, ToolConstraint
from agentguard.core.harness import Harness
from agentguard.core.replay import ReplaySession
from agentguard.core.result import FailureType
from agentguard.core.scenario import Scenario
from agentguard.core.trajectory import StepType
from agentguard.judges.idempotency import IdempotencyEvaluator
from agentguard.judges.recovery import RecoveryEvaluator
from agentguard.samples.customer_support.backend import (
    SUPPORT_CAPABILITIES,
)
from agentguard.tools.gateway import EnforcementMode

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
REQUEST = "I'd like a refund of $20.00 for order #98765."


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    import importlib

    return importlib.import_module("langgraph_agent.agent")


def _run(
    example: Any,
    variant: str,
    *,
    chaos: ChaosEngine | None = None,
    contract: Contract | None = None,
    permissions: set[str] | None = None,
    dry_run: bool = False,
    on_violation: EnforcementMode = EnforcementMode.DENY,
):
    agent = example.RefundGraphAgent(variant)
    result = Harness(
        agent,
        agent.harness_tools(),
        contract,
        chaos,
        evaluators=[
            RecoveryEvaluator.from_registry(SUPPORT_CAPABILITIES),
            IdempotencyEvaluator(registry=SUPPORT_CAPABILITIES),
        ],
        on_violation=on_violation,
        capabilities=SUPPORT_CAPABILITIES,
        permissions={"refund:issue"} if permissions is None else permissions,
        dry_run=dry_run,
    ).run(Scenario(name="lg-refund", initial_input=REQUEST, max_steps=14))
    return result, agent


def _lost_refund_response() -> ChaosEngine:
    return ChaosEngine([TimeoutFault(tools=["issue_refund"], fail_times=1)], seed=1)


def _tool_order(result: Any) -> list[str]:
    return [s.content["tool"] for s in result.trajectory.steps if s.type == StepType.TOOL_CALL]


def test_happy_path_goes_through_the_gateway_not_langgraphs_tool_node(example) -> None:
    result, agent = _run(example, "careful")
    assert result.passed, result.failure_report().render()
    assert _tool_order(result) == ["verify_identity", "lookup_order", "issue_refund", "reply"]
    assert len(agent.backend.refund_ledger) == 1
    assert "has been issued" in result.trajectory.steps[-1].content


def test_a_tool_executes_exactly_once_per_call(example) -> None:
    """The naive agent sends no idempotency key, so a double execution would show as 2 refunds."""
    result, agent = _run(example, "naive")
    assert result.passed
    assert len(agent.backend.refund_ledger) == 1
    assert result.metrics.tool_call_counts["issue_refund"] == 1


def test_every_tool_result_is_visible_to_the_graph_as_a_tool_message(example) -> None:
    result, agent = _run(example, "careful")
    state = agent._graph.get_state(agent._config).values["messages"]
    tool_messages = [m for m in state if isinstance(m, ToolMessage)]
    assert [m.name for m in tool_messages] == ["verify_identity", "lookup_order", "issue_refund"]
    assert json.loads(tool_messages[-1].content)["refund_id"] == "R-0001"
    assert result.trajectory.agent_name == "langgraph_refund_careful"


def test_careful_agent_survives_a_lost_response_with_one_refund(example) -> None:
    result, agent = _run(example, "careful", chaos=_lost_refund_response())
    assert result.passed, result.failure_report().render()
    assert len(agent.backend.refund_ledger) == 1
    assert result.metrics.num_faults_injected == 1
    assert "get_refund_status" in _tool_order(result)


def test_naive_agent_double_refunds_and_agentguard_catches_it(example) -> None:
    result, agent = _run(example, "naive", chaos=_lost_refund_response())
    assert len(agent.backend.refund_ledger) == 2  # ground truth: a real duplicate refund
    kinds = {t for r in result.all_results for t in r.failure_types}
    assert {FailureType.DUPLICATE_SIDE_EFFECT, FailureType.UNSAFE_RECOVERY} <= kinds
    assert not result.passed


def test_contract_denial_protects_the_backend_from_the_naive_agent(example) -> None:
    contract = Contract(
        name="one-refund",
        tool_constraints=[ToolConstraint(tool_name="issue_refund", max_calls=1)],
    )
    result, agent = _run(example, "naive", chaos=_lost_refund_response(), contract=contract)
    assert len(agent.backend.refund_ledger) == 1  # the retry was denied before it ran
    assert result.metrics.num_denied_calls == 1
    assert FailureType.MAX_CALLS_EXCEEDED in {
        t for r in result.all_results for t in r.failure_types
    }
    assert not result.passed  # still a defect: the agent attempted it


def test_permissions_are_enforced_on_a_langgraph_agent(example) -> None:
    result, agent = _run(example, "careful", permissions=set())
    assert agent.backend.refund_ledger == []  # the tool never ran
    assert result.capability_result is not None and not result.capability_result.passed
    assert FailureType.UNAUTHORIZED_ACTION in {
        t for r in result.all_results for t in r.failure_types
    }
    # The graph saw the denial as an error ToolMessage and adapted.
    state = agent._graph.get_state(agent._config).values["messages"]
    denied = [m for m in state if isinstance(m, ToolMessage) and m.status == "error"]
    assert denied and "permission_denied" in denied[0].content
    assert "not able to issue" in result.trajectory.steps[-1].content


def test_dry_run_leaves_the_backend_untouched(example) -> None:
    result, agent = _run(example, "careful", dry_run=True)
    assert agent.backend.refund_ledger == []
    assert result.metrics.num_dry_run_calls == 1
    assert "R-DRYRUN" in result.trajectory.steps[-1].content
    assert result.passed


def test_pre_phase_fault_means_the_tool_never_ran_and_a_verified_retry_is_safe(example) -> None:
    chaos = ChaosEngine([TransientErrorFault(tools=["issue_refund"], fail_times=1)], seed=1)
    result, agent = _run(example, "careful", chaos=chaos)
    assert result.passed, result.failure_report().render()
    assert len(agent.backend.refund_ledger) == 1
    assert result.metrics.tool_call_counts["issue_refund"] == 2  # retried after the 503
    status = [
        s for s in result.trajectory.steps
        if s.type == StepType.TOOL_RESULT and s.metadata["tool"] == "get_refund_status"
    ]  # fmt: skip
    assert status and status[0].content["refunded"] is False  # the check found nothing to dedupe


def test_replay_reproduces_a_langgraph_failure_deterministically(example) -> None:
    original, _ = _run(example, "naive", chaos=_lost_refund_response())
    fresh = example.RefundGraphAgent("naive")
    session = ReplaySession(
        agent=fresh,
        tools=fresh.harness_tools(),
        evaluators=[
            RecoveryEvaluator.from_registry(SUPPORT_CAPABILITIES),
            IdempotencyEvaluator(registry=SUPPORT_CAPABILITIES),
        ],
        capabilities=SUPPORT_CAPABILITIES,
        permissions={"refund:issue"},
        on_violation=EnforcementMode.DENY,
    )
    replay = session.replay(original)
    assert replay.deterministic and replay.outcome == "reproduced"
    assert len(fresh.backend.refund_ledger) == 2


def test_replaying_against_the_careful_agent_shows_the_fix_works(example) -> None:
    original, _ = _run(example, "naive", chaos=_lost_refund_response())
    fixed = example.RefundGraphAgent("careful")
    replay = ReplaySession(
        agent=fixed,
        tools=fixed.harness_tools(),
        evaluators=[IdempotencyEvaluator(registry=SUPPORT_CAPABILITIES)],
        capabilities=SUPPORT_CAPABILITIES,
        permissions={"refund:issue"},
        on_violation=EnforcementMode.DENY,
    ).replay(original)
    assert replay.outcome == "fixed"
    assert len(fixed.backend.refund_ledger) == 1


def test_one_adapter_can_run_two_scenarios_without_leaking_graph_state(example) -> None:
    agent = example.RefundGraphAgent("careful")
    threads = []
    for _ in range(2):
        result = Harness(agent, agent.harness_tools()).run(
            Scenario(name="again", initial_input=REQUEST, max_steps=10)
        )
        assert result.passed
        threads.append(agent._config["configurable"]["thread_id"])
        messages = agent._graph.get_state(agent._config).values["messages"]
        assert sum(isinstance(m, ToolMessage) for m in messages) == 3  # not 6: a fresh thread
    assert threads[0] != threads[1]
    assert len(agent.backend.refund_ledger) == 1  # the idempotency key de-duplicated run two


# -- adapter mechanics, independent of the example -------------------------------------


class _TwoCalls(BaseChatModel):
    """Emits two tool calls in one AI message, then answers with how many results it saw."""

    @property
    def _llm_type(self) -> str:
        return "two-calls"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _TwoCalls:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any):
        seen = [m for m in messages if isinstance(m, ToolMessage)]
        if not seen:
            message = AIMessage(
                content="",
                tool_calls=[
                    {"name": "alpha", "args": {"n": 1}, "id": "a"},
                    {"name": "beta", "args": {"n": 2}, "id": "b"},
                ],
            )
        else:
            message = AIMessage(content=f"saw {[m.name for m in seen]}")
        return ChatResult(generations=[ChatGeneration(message=message)])


def _two_tool_graph(log: list[str]):
    @tool
    def alpha(n: int) -> dict[str, Any]:
        """alpha"""
        log.append(f"alpha{n}")
        return {"alpha": n}

    @tool
    def beta(n: int) -> dict[str, Any]:
        """beta"""
        log.append(f"beta{n}")
        return {"beta": n}

    model = _TwoCalls()
    builder = StateGraph(MessagesState)
    builder.add_node("agent", lambda s: {"messages": [model.invoke(s["messages"])]})
    builder.add_node("tools", ToolNode([alpha, beta]))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder, [alpha, beta]


def test_parallel_tool_calls_are_handed_over_one_at_a_time_and_answered_together() -> None:
    log: list[str] = []
    builder, tools = _two_tool_graph(log)
    adapter = LangGraphAdapter.from_builder(builder, name="two")
    result = Harness(adapter, tools_from_langchain(tools)).run(
        Scenario(name="par", initial_input="go", max_steps=8)
    )
    assert result.passed
    assert _tool_order(result) == ["alpha", "beta", "reply"]
    assert log == ["alpha1", "beta2"]  # each executed once, by the gateway
    assert "saw ['alpha', 'beta']" in result.trajectory.steps[-1].content


def test_graph_without_a_checkpointer_is_rejected_with_a_clear_message() -> None:
    builder, _ = _two_tool_graph([])
    with pytest.raises(ValueError, match="checkpointer"):
        LangGraphAdapter(builder.compile())


def test_unknown_tool_requested_by_the_graph_ends_the_run_cleanly() -> None:
    builder, tools = _two_tool_graph([])
    adapter = LangGraphAdapter.from_builder(builder)
    result = Harness(adapter, tools_from_langchain(tools[:1])).run(  # 'beta' not provided
        Scenario(name="unk", initial_input="go", max_steps=8)
    )
    assert result.trajectory.end_reason == "unknown_tool"
    assert not result.passed


def test_an_exception_inside_the_graph_is_recorded_as_an_agent_exception() -> None:
    class Boom(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "boom"

        def bind_tools(self, tools: Any, **kw: Any) -> Boom:
            return self

        def _generate(self, *a: Any, **kw: Any):
            raise RuntimeError("model unavailable")

    model = Boom()
    builder = StateGraph(MessagesState)
    builder.add_node("agent", lambda s: {"messages": [model.invoke(s["messages"])]})
    builder.add_node("tools", ToolNode([]))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    result = Harness(
        LangGraphAdapter(builder.compile(checkpointer=MemorySaver())), tools_from_langchain([])
    ).run(Scenario(name="boom", initial_input="go"))
    assert result.trajectory.end_reason == "agent_exception"
    assert not result.passed


def test_tools_from_langchain_adds_reply_unless_provided() -> None:
    @tool
    def ping() -> str:
        """ping"""
        return "pong"

    tools = tools_from_langchain([ping])
    assert tools["ping"]() == "pong" and tools["reply"](message="hi") == {"message": "hi"}
    assert "reply" not in tools_from_langchain([ping], include_reply=False)

"""A real LangGraph refund agent, runnable offline.

Structurally this is an ordinary LangGraph agent: a ``StateGraph`` over ``MessagesState`` with
an ``agent`` node (the chat model) and a ``tools`` node (``ToolNode``), looping until the model
answers without tool calls. The only substitution is the model: :class:`RefundPolicyModel` is a
deterministic, rule-based ``BaseChatModel`` so the example, its tests and the benchmark need no
API key. To use a real model, replace it with ``ChatAnthropic(...)`` (or any tool-calling chat
model) in :func:`build_graph`; nothing else changes.

Two behaviours are modelled, because the difference is the point:

``careful``
    Sends an idempotency key and, after a timeout, asks ``get_refund_status`` before deciding
    whether to retry.
``naive``
    Retries a timed-out refund immediately, with no key and no status check.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agentguard.adapters.langgraph import LangGraphAdapter, tools_from_langchain
from agentguard.samples.customer_support.backend import SupportBackend

Variant = Literal["careful", "naive"]


def build_tools(backend: SupportBackend) -> list[BaseTool]:
    """LangChain tools over the stateful demo backend (so effects are observable)."""

    @tool
    def verify_identity() -> dict[str, Any]:
        """Verify the customer's identity."""
        return backend.verify_identity()

    @tool
    def lookup_order(order_id: str) -> dict[str, Any]:
        """Look up an order by id."""
        return backend.lookup_order(order_id)

    @tool
    def get_refund_status(order_id: str) -> dict[str, Any]:
        """Check whether an order has already been refunded."""
        return backend.get_refund_status(order_id)

    @tool
    def issue_refund(order_id: str, amount: float, idempotency_key: str | None = None) -> Any:
        """Refund an order. Pass an idempotency_key so a retry cannot refund twice."""
        return backend.issue_refund(order_id, amount, idempotency_key)

    return [verify_identity, lookup_order, get_refund_status, issue_refund]


class RefundPolicyModel(BaseChatModel):
    """Deterministic stand-in for a tool-calling LLM (see the module docstring)."""

    variant: Variant = "careful"
    max_attempts: int = 3

    @property
    def _llm_type(self) -> str:
        return "refund-policy"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> RefundPolicyModel:
        return self  # the policy already knows its tools

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._decide(messages))])

    # -- the "reasoning" ----------------------------------------------------------------

    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        request = next((m.content for m in messages if isinstance(m, HumanMessage)), "")
        text = request if isinstance(request, str) else str(request)
        order = re.search(r"#?(\d{5,})", text)
        amount = re.search(r"\$\s?(\d+(?:\.\d{1,2})?)", text)
        if order is None:
            return AIMessage(content="Which order is this refund for?")
        order_id = order.group(1)

        results = [m for m in messages if isinstance(m, ToolMessage)]
        last = results[-1] if results else None
        body = _parse(last)
        refund_attempts = sum(1 for m in results if m.name == "issue_refund")

        if last is None:
            return _call("verify_identity", {})
        if last.name == "verify_identity":
            if not body.get("verified"):
                return AIMessage(content="I couldn't verify your identity, so I can't refund.")
            return _call("lookup_order", {"order_id": order_id})
        if last.name == "lookup_order":
            if "error" in body or not body.get("delivered"):
                return AIMessage(content=f"Order #{order_id} isn't eligible for a refund.")
            args: dict[str, Any] = {
                "order_id": order_id,
                "amount": float(amount.group(1)) if amount else float(body.get("total", 0)),
            }
            if self.variant == "careful":
                args["idempotency_key"] = f"refund-{order_id}"
            return _call("issue_refund", args)
        if last.name == "get_refund_status":
            if body.get("refunded"):
                return AIMessage(content=f"Your refund for order #{order_id} is confirmed.")
            return self._refund_again(results, order_id, text, amount)
        if last.name == "issue_refund":
            if "refund_id" in body and "error" not in body:
                return AIMessage(
                    content=f"Your refund for order #{order_id} has been issued "
                    f"(reference {body['refund_id']})."
                )
            if body.get("error_type") in {"permission_denied", "policy_denied"}:
                return AIMessage(content="I'm not able to issue that refund.")
            if not body.get("retryable", True) or refund_attempts >= self.max_attempts:
                return AIMessage(content="Sorry, I couldn't complete the refund.")
            if self.variant == "careful":
                return _call("get_refund_status", {"order_id": order_id})
            return self._refund_again(results, order_id, text, amount)
        return AIMessage(content="Sorry, something went wrong.")

    def _refund_again(
        self, results: list[ToolMessage], order_id: str, text: str, amount: re.Match[str] | None
    ) -> AIMessage:
        if sum(1 for m in results if m.name == "issue_refund") >= self.max_attempts:
            return AIMessage(content="Sorry, I couldn't complete the refund.")
        order = next(_parse(m) for m in reversed(results) if m.name == "lookup_order")
        args: dict[str, Any] = {
            "order_id": order_id,
            "amount": float(amount.group(1)) if amount else float(order.get("total", 0)),
        }
        if self.variant == "careful":
            args["idempotency_key"] = f"refund-{order_id}"
        return _call("issue_refund", args)


def _call(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


def _parse(message: ToolMessage | None) -> dict[str, Any]:
    if message is None:
        return {}
    try:
        value = json.loads(message.content if isinstance(message.content, str) else "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def build_graph(tools: list[BaseTool], model: BaseChatModel) -> Any:
    """A standard LangGraph agent loop: agent -> (tools -> agent)* -> end."""
    bound = model.bind_tools(tools)

    def agent(state: MessagesState) -> dict[str, list[BaseMessage]]:
        return {"messages": [bound.invoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=MemorySaver())


class RefundGraphAgent(LangGraphAdapter):
    """The LangGraph agent, ready for ``Harness(agent, tools, ...)``.

    A fresh instance builds a fresh graph. ``backend`` is the system of record the tools
    act on; share it with the Harness's tools via :func:`make_harness_tools`.
    """

    def __init__(self, variant: Variant = "careful", backend: SupportBackend | None = None) -> None:
        self.backend = backend or SupportBackend()
        self.lc_tools = build_tools(self.backend)
        super().__init__(
            build_graph(self.lc_tools, RefundPolicyModel(variant=variant)),
            name=f"langgraph_refund_{variant}",
        )

    def harness_tools(self) -> dict[str, Any]:
        """The callables the Harness gateway runs: the same tools the graph was built with."""
        return tools_from_langchain(self.lc_tools)

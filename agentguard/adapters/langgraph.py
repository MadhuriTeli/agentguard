"""LangGraph adapter: run a real LangGraph agent under AgentGuard.

A LangGraph agent normally executes its own tools inside a ``ToolNode``, which would put every
tool call outside AgentGuard's reach. This adapter keeps the graph in charge of *deciding* and
AgentGuard in charge of *acting*:

1. The graph runs until it is about to enter its tools node (``interrupt_before``).
2. The adapter reads the pending ``tool_calls`` from the last AI message and hands them, one at
   a time, to the Harness as ordinary actions. The Harness sends each through the
   :class:`~agentguard.tools.gateway.ToolGateway`: permissions, contract, dry-run, chaos and
   recording all apply exactly as for a native agent.
3. The gateway's observation is written back into the graph as a ``ToolMessage`` (as if the tools
   node had run: ``update_state(..., as_node="tools")``) and the graph resumes.
4. When the graph finishes without further tool calls, its final answer becomes the ``reply``
   action.

LangGraph's own tools node therefore never executes; the callables you give the Harness
(:func:`tools_from_langchain` builds them from the same LangChain tools) are the only code that
touches the outside world.

Requirements and limits: the graph needs a checkpointer (so it can pause and be updated), its
tool-executing node must be named ``tools`` (or pass ``tools_node=``), and execution is
synchronous. Install the extra with ``pip install 'agentguard[langgraph]'``.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from agentguard.adapters.base import AgentExecution, ExecutionContext
from agentguard.core.observations import is_failed_observation

__all__ = ["LangGraphAdapter", "tools_from_langchain"]


def tools_from_langchain(
    tools: Sequence[Any], *, include_reply: bool = True
) -> dict[str, Callable[..., Any]]:
    """Turn LangChain tools into the ``{name: callable(**args)}`` dict the Harness expects.

    Pass the *same* tool objects to your graph's ``ToolNode``. ``reply`` (how an agent ends a
    conversation) is added unless you provide one.
    """
    bound: dict[str, Callable[..., Any]] = {}
    for tool in tools:
        bound[tool.name] = _bind(tool)
    if include_reply and "reply" not in bound:
        bound["reply"] = lambda message="": {"message": message}
    return bound


def _bind(tool: Any) -> Callable[..., Any]:
    def call(**kwargs: Any) -> Any:
        return tool.invoke(kwargs)

    call.__name__ = str(tool.name)
    return call


def message_text(message: BaseMessage | None) -> str:
    """The plain text of a message (handles providers that return lists of content blocks)."""
    if message is None:
        return ""
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


class LangGraphAdapter:
    """Presents a compiled LangGraph graph as an :class:`~agentguard.adapters.base.AgentAdapter`."""

    def __init__(
        self,
        graph: Any,
        *,
        name: str | None = None,
        tools_node: str = "tools",
        recursion_limit: int = 100,
    ) -> None:
        if getattr(graph, "checkpointer", None) in (None, False):
            raise ValueError(
                "LangGraphAdapter needs a graph compiled with a checkpointer "
                "(e.g. builder.compile(checkpointer=MemorySaver())) so it can pause before "
                "the tools node; or use LangGraphAdapter.from_builder(builder)."
            )
        self._graph = graph
        self._name = name or str(getattr(graph, "name", None) or "langgraph_agent")
        self._tools_node = tools_node
        self._recursion_limit = recursion_limit
        self._config: dict[str, Any] = {}
        self._pending: list[dict[str, Any]] = []
        self._inflight: dict[str, Any] | None = None
        self._answers: list[ToolMessage] = []

    @classmethod
    def from_builder(cls, builder: Any, **kwargs: Any) -> LangGraphAdapter:
        """Compile an uncompiled ``StateGraph`` with an in-memory checkpointer."""
        from langgraph.checkpoint.memory import MemorySaver

        return cls(builder.compile(checkpointer=MemorySaver()), **kwargs)

    @property
    def name(self) -> str:
        return self._name

    # -- AgentAdapter -------------------------------------------------------------------

    def run(self, observation: Any, context: ExecutionContext) -> AgentExecution:
        if context.step_number == 0 or not self._config:
            self._begin()
            self._advance({"messages": [HumanMessage(content=_text_of(observation))]})
        else:
            self._answer(observation)
            if not self._pending:
                self._graph.update_state(
                    self._config, {"messages": self._answers}, as_node=self._tools_node
                )
                self._answers = []
                self._advance(None)
        return AgentExecution(action=self._next_action())

    # -- internals ----------------------------------------------------------------------

    def _begin(self) -> None:
        # A fresh thread per scenario: nothing leaks between runs of the same adapter.
        self._config = {
            "configurable": {"thread_id": f"agentguard-{uuid.uuid4()}"},
            "recursion_limit": self._recursion_limit,
        }
        self._pending, self._answers, self._inflight = [], [], None

    def _advance(self, payload: Any) -> None:
        """Run the graph until it pauses before the tools node or finishes."""
        self._graph.invoke(payload, self._config, interrupt_before=[self._tools_node])
        snapshot = self._graph.get_state(self._config)
        if self._tools_node in (snapshot.next or ()):
            last = _last_message(snapshot)
            self._pending = list(getattr(last, "tool_calls", None) or [])

    def _answer(self, observation: Any) -> None:
        """Record the gateway's observation as the ToolMessage for the call in flight."""
        call = self._inflight
        if call is None:
            return
        content = observation if isinstance(observation, str) else _dump(observation)
        self._answers.append(
            ToolMessage(
                content=content,
                tool_call_id=call["id"],
                name=call["name"],
                status="error" if is_failed_observation(observation) else "success",
            )
        )
        self._inflight = None

    def _next_action(self) -> dict[str, Any]:
        if self._pending:
            call = self._pending.pop(0)
            self._inflight = call
            return {"tool": call["name"], "args": dict(call.get("args") or {})}
        # The graph finished: its last AI message is the answer to the user.
        message = _last_message(self._graph.get_state(self._config))
        return {"tool": "reply", "args": {"message": message_text(message)}}


def _last_message(snapshot: Any) -> BaseMessage | None:
    messages = (snapshot.values or {}).get("messages") or []
    return messages[-1] if messages else None


def _text_of(observation: Any) -> str:
    return observation if isinstance(observation, str) else _dump(observation)


def _dump(value: Any) -> str:
    return json.dumps(value, default=str)

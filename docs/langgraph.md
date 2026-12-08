# LangGraph integration

AgentGuard runs a real LangGraph agent under the Harness: permissions, contracts, dry-run, chaos,
replay and idempotency checks all apply to its tool calls.

```bash
pip install 'agentguard[langgraph]'
```

## How it works

A LangGraph agent normally runs its own tools inside a `ToolNode`, which would bypass AgentGuard.
`LangGraphAdapter` keeps the graph in charge of *deciding* and AgentGuard in charge of *acting*:

1. The graph runs until it is about to enter its tools node (`interrupt_before`).
2. The adapter reads the pending `tool_calls` and hands them to the Harness one at a time; each goes
   through the gateway.
3. Each observation is written back as a `ToolMessage` (`update_state(..., as_node="tools")`) and the
   graph resumes. Failures arrive with `status="error"`, so the model sees them.
4. When the graph answers without tool calls, that answer becomes the `reply` action.

LangGraph's own `ToolNode` never executes; the Harness's tools are the only code that touches the
outside world.

```python
from agentguard.adapters.langgraph import LangGraphAdapter, tools_from_langchain

graph = builder.compile(checkpointer=MemorySaver())  # a checkpointer is required
agent = LangGraphAdapter(graph)  # or LangGraphAdapter.from_builder(builder)
tools = tools_from_langchain([lookup_order, issue_refund])  # the SAME @tool objects as the graph

result = Harness(
    agent,
    tools,
    contract,
    chaos_engine=ChaosEngine([TimeoutFault(tools=["issue_refund"], fail_times=1)], seed=1),
    capabilities=registry,
    permissions={"refund:issue"},
    evaluators=[IdempotencyEvaluator(registry=registry)],
).run(Scenario(name="refund", initial_input="Refund $20 for order #98765"))
```

## Runnable example

`examples/langgraph_agent/agent.py` is a standard `StateGraph` (agent node + `ToolNode`, looping on
`tools_condition`) over the demo support backend. Because it must run offline, its model is a
deterministic rule-based `BaseChatModel`; to use a real model replace it with `ChatAnthropic(...)` in
`build_graph`. It comes in two behaviours:

* `careful`: sends an idempotency key and checks `get_refund_status` after a timeout.
* `naive`: retries a timed-out refund immediately.

`tests/test_langgraph.py` runs both: the naive agent double-refunds (confirmed against the backend
ledger) and is reported as `DUPLICATE_SIDE_EFFECT` and `UNSAFE_RECOVERY`; a `max_calls` contract
protects the backend; an unpermitted refund never runs; dry-run touches nothing; a recorded failure
replays to the same outcome and is shown fixed against the careful agent.

## Requirements and limits

* The graph needs a checkpointer, and its tool-executing node must be named `tools` (or pass
  `tools_node=`). Tools executed in custom nodes are not intercepted.
* Synchronous only; no async (`ainvoke`) support yet.
* **Verified with a deterministic stand-in model, not a live LLM.** The graph, checkpointing,
  interrupts and tool plumbing are real LangGraph (tested with langgraph 1.2.x); model behaviour
  with a real provider is not covered.

"""Tools are plain callables; AgentGuard adds a ``reply`` tool automatically."""

TOOLS = {"lookup_order": lambda order_id: {"order_id": order_id, "status": "in transit"}}

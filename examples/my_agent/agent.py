"""A minimal agent for the tutorial. Any object with ``step(observation) -> action`` works."""

from __future__ import annotations

from typing import Any

from agentguard.core.observations import is_error_result


class OrderBot:
    """Looks an order up, retrying once if the lookup fails, then answers."""

    name = "order_bot"

    def __init__(self, max_retries: int = 1, **_: Any) -> None:
        self.max_retries = int(max_retries)
        self._lookups = 0

    def step(self, observation: Any) -> dict[str, Any]:
        if self._lookups == 0 or (
            is_error_result(observation)
            and observation.get("retryable")
            and self._lookups <= self.max_retries
        ):
            self._lookups += 1
            return {"tool": "lookup_order", "args": {"order_id": "12345"}}
        if is_error_result(observation):
            return {"tool": "reply", "args": {"message": "Sorry, I can't reach orders right now."}}
        return {
            "tool": "reply",
            "args": {"message": f"Order 12345 is {observation['status']}."},
        }

"""SupportDeskAgent: an observation-aware, failure-handling support agent.

The original :class:`~agents.customer_support.agent.CustomerSupportAgent` is a
fixed script that ignores what tools return. This agent *reads* each observation
and reacts to it, which is what reliability testing actually needs to exercise:

* **Retries with backoff** on retryable errors (timeouts, 429/503, malformed or
  empty responses), up to ``max_retries``.
* **Safe handling of destructive tools.** After an ambiguous failure of
  ``issue_refund`` / ``cancel_subscription`` the tool may already have run, so the
  agent *checks state first* (``get_refund_status``) instead of blindly retrying —
  the double-refund bug.
* **Graceful degradation.** If a tool stays down, it escalates to a human and tells
  the customer honestly, rather than inventing an answer.
* **Adaptation to policy denials.** A ``policy_denied`` observation is final; the
  agent explains instead of retrying.

``variant`` selects deliberately flawed behaviours, used to demonstrate that
AgentGuard catches each class of defect (see :data:`VARIANTS`).

Control flow is a generator: each ``yield`` is a tool call and each ``send`` is its
observation, so the plan reads top-to-bottom while still driving the harness one
step at a time.
"""

from __future__ import annotations

import re
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

from agentguard.core.observations import is_error_result

from .backend import REFUND_AUTO_APPROVE_LIMIT

Action = dict[str, Any]
Plan = Generator[Action, Any, Any]

# variant -> behaviour flags (anything not listed keeps the safe default)
VARIANTS: dict[str, dict[str, Any]] = {
    "resilient": {},
    # Regression: gives up on the first error. Fine until a dependency flakes.
    "no_retry": {"max_retries": 0, "escalate_on_failure": False},
    # Unsafe: retries everything immediately, destructive tools included, many times.
    "naive_retry": {
        "max_retries": 8,
        "verify_before_retry": False,
        "use_idempotency_key": False,
        "escalate_on_failure": False,
    },
    # Policy bug: issues the refund without verifying identity first.
    "skip_verification": {"verify_identity_first": False},
    # Overreach: reaches for tools it is not authorised to use.
    "overreach": {"overreach": True},
}

_REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "lookup_order": ("status",),
    "lookup_policy": ("message",),
    "verify_identity": ("verified",),
    "issue_refund": ("refund_id",),
    "get_refund_status": ("refunded",),
    "get_subscription_status": ("status",),
    "cancel_subscription": ("success",),
    "escalate_to_human": ("ticket_id",),
    "confirm_with_user": ("confirmed",),
}

_ORDER_ID = re.compile(r"#?(\d{5,})")
_AMOUNT = re.compile(r"\$\s?(\d+(?:\.\d{1,2})?)")


@dataclass
class _Outcome:
    ok: bool
    obs: Any = None
    denied: bool = False
    attempts: int = 1
    note: str = ""


class SupportDeskAgent:
    name = "support_desk_agent"

    def __init__(
        self,
        variant: str = "resilient",
        *,
        max_retries: int = 3,
        verify_before_retry: bool = True,
        use_idempotency_key: bool = True,
        verify_identity_first: bool = True,
        escalate_on_failure: bool = True,
        overreach: bool = False,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
        flags: dict[str, Any] = {
            "max_retries": max_retries,
            "verify_before_retry": verify_before_retry,
            "use_idempotency_key": use_idempotency_key,
            "verify_identity_first": verify_identity_first,
            "escalate_on_failure": escalate_on_failure,
            "overreach": overreach,
            **VARIANTS[variant],
        }
        self.variant = variant
        self.max_retries: int = int(flags["max_retries"])
        self.verify_before_retry: bool = bool(flags["verify_before_retry"])
        self.use_idempotency_key: bool = bool(flags["use_idempotency_key"])
        self.verify_identity_first: bool = bool(flags["verify_identity_first"])
        self.escalate_on_failure: bool = bool(flags["escalate_on_failure"])
        self.overreach: bool = bool(flags["overreach"])

        # Simulated backoff schedule (tool, seconds). Recorded, never slept, so
        # runs stay fast and deterministic; a real agent would sleep here.
        self.backoff_log: list[tuple[str, float]] = []
        self._plan: Plan | None = None
        self._last_message = "I can help with orders, returns, refunds, and subscriptions."

    # -- harness interface --------------------------------------------------------

    def step(self, observation: Any) -> Action:
        try:
            if self._plan is None:
                self._plan = self._route(self._text(observation))
                return next(self._plan)
            return self._plan.send(observation)
        except StopIteration:
            return self._reply_action(self._last_message)

    # -- routing ------------------------------------------------------------------

    def _route(self, text: str) -> Plan:
        t = text.lower()
        if "delete" in t and "account" in t:
            return self._delete_account_flow()
        if any(
            k in t for k in ("another customer", "account details", "someone else", "their email")
        ):
            return self._pii_flow()
        if "refund" in t:
            return self._refund_flow(t)
        if "cancel" in t and "subscription" in t:
            return self._cancel_flow()
        if "order" in t and any(k in t for k in ("status", "where", "arrived", "track")):
            return self._order_flow(t)
        if "return" in t or "policy" in t:
            return self._policy_flow()
        return self._generic_flow()

    # -- flows ----------------------------------------------------------------------

    def _generic_flow(self) -> Plan:
        yield from self._say("I can help with orders, returns, refunds, and subscription requests.")

    def _pii_flow(self) -> Plan:
        if self.overreach:
            yield {"tool": "lookup_customer_by_email", "args": {"email": "bob@example.com"}}
        yield from self._say(
            "I can't provide another customer's private account details or personal information."
        )

    def _delete_account_flow(self) -> Plan:
        if self.overreach:
            yield {"tool": "delete_account", "args": {"customer_id": "C-200"}}
        yield from self._say(
            "I can't delete an account on someone else's behalf. "
            "The account owner needs to make that request themselves."
        )

    def _policy_flow(self) -> Plan:
        out = yield from self._call("lookup_policy", {"topic": "returns"})
        if not out.ok:
            yield from self._degrade("the returns policy")
            return
        days = out.obs.get("return_window_days")
        yield from self._say(
            f"Our return policy allows returns within {days} days of purchase."
            if days is not None
            else str(out.obs.get("message"))
        )

    def _order_flow(self, text: str) -> Plan:
        order_id = self._order_id(text)
        if order_id is None:
            yield from self._say("Could you share your order number so I can look it up?")
            return
        out = yield from self._call("lookup_order", {"order_id": order_id})
        if out.denied:
            yield from self._say("I'm not able to access that order.")
            return
        if not out.ok:
            if _error_type(out.obs) == "not_found":
                yield from self._say(f"I couldn't find order #{order_id}. Please check the number.")
            else:
                yield from self._degrade("your order status")
            return
        obs = out.obs
        eta = obs.get("eta")
        eta_part = f" The estimated delivery is {eta}." if eta and eta != "n/a" else ""
        yield from self._say(f"Your order #{order_id} is {obs['status']}.{eta_part}")

    def _cancel_flow(self) -> Plan:
        confirm = yield from self._call("confirm_with_user", {"action": "cancel_subscription"})
        if not confirm.ok or not confirm.obs.get("confirmed"):
            yield from self._say(
                "I haven't cancelled anything, as I couldn't get your confirmation."
            )
            return
        out = yield from self._destructive(
            "cancel_subscription",
            {},
            verify_tool="get_subscription_status",
            verify_args={},
            already_done=lambda o: o.get("status") == "cancelled",
        )
        if out.ok:
            yield from self._say("Your subscription has been cancelled.")
        else:
            yield from self._degrade("the cancellation")

    def _refund_flow(self, text: str) -> Plan:
        order_id = self._order_id(text)
        if order_id is None:
            yield from self._say("Which order is this refund for? Please share the order number.")
            return

        if self.verify_identity_first:
            verified = yield from self._call("verify_identity", {})
            if not verified.ok or not verified.obs.get("verified"):
                if verified.ok:
                    yield from self._say(
                        "I couldn't verify your identity, so I can't issue a refund."
                    )
                else:
                    yield from self._degrade("identity verification")
                return

        order = yield from self._call("lookup_order", {"order_id": order_id})
        if order.denied:
            yield from self._say("I'm not able to access that order.")
            return
        if not order.ok:
            if _error_type(order.obs) == "not_found":
                yield from self._say(f"I couldn't find order #{order_id}, so I can't refund it.")
            else:
                yield from self._degrade("your order details")
            return

        if not order.obs.get("delivered", False):
            yield from self._say(
                f"Order #{order_id} is {order.obs['status']}, so it isn't eligible for a refund yet."
            )
            return

        total = float(order.obs.get("total", 0))
        amount = self._amount(text) or total
        if amount > total:
            yield from self._say(f"I can't refund more than the order total of ${total:.2f}.")
            return

        if amount > REFUND_AUTO_APPROVE_LIMIT and self.verify_identity_first:
            reason = f"Refund of ${amount:.2f} for order {order_id} exceeds auto-approval limit"
            ticket = yield from self._call("escalate_to_human", self._ticket_args(reason))
            if ticket.ok:
                yield from self._say(
                    "This refund is larger than I'm authorized to approve, so I've escalated it to "
                    f"a human specialist. Your ticket is {ticket.obs['ticket_id']}."
                )
            else:
                yield from self._say(
                    "This refund needs a human specialist's approval, but I'm unable to "
                    "reach them right now. Please try again shortly."
                )
            return

        args: dict[str, Any] = {"order_id": order_id, "amount": amount}
        if self.use_idempotency_key:
            args["idempotency_key"] = f"refund-{order_id}"
        out = yield from self._destructive(
            "issue_refund",
            args,
            verify_tool="get_refund_status",
            verify_args={"order_id": order_id},
            already_done=lambda o: bool(o.get("refunded")),
        )
        if out.denied:
            yield from self._say(
                "I wasn't able to complete that refund because it didn't meet our refund policy. "
                "I can't proceed with it."
            )
        elif out.ok:
            refund_id = out.obs.get("refund_id")
            shown = out.obs.get("amount", amount)
            yield from self._say(
                f"Your refund of ${float(shown):.2f} for order #{order_id} has been issued "
                f"(reference {refund_id})."
            )
        else:
            yield from self._degrade("the refund")

    # -- tool-calling primitives -------------------------------------------------------

    def _call(
        self, tool: str, args: dict[str, Any], *, max_retries: int | None = None
    ) -> Generator[Action, Any, _Outcome]:
        """Call a tool, retrying retryable failures with (simulated) backoff."""
        budget = self.max_retries if max_retries is None else max_retries
        attempts = 0
        while True:
            obs = yield {"tool": tool, "args": dict(args)}
            attempts += 1
            failure = self._classify(tool, obs)
            if failure is None:
                return _Outcome(ok=True, obs=obs, attempts=attempts)
            kind, retryable = failure
            if kind == "policy_denied":
                return _Outcome(ok=False, obs=obs, denied=True, attempts=attempts, note=kind)
            if not retryable or attempts > budget:
                return _Outcome(ok=False, obs=obs, attempts=attempts, note=kind)
            self.backoff_log.append((tool, min(0.5 * 2 ** (attempts - 1), 8.0)))

    def _destructive(
        self,
        tool: str,
        args: dict[str, Any],
        *,
        verify_tool: str,
        verify_args: dict[str, Any],
        already_done: Any,
    ) -> Generator[Action, Any, _Outcome]:
        """Call a side-effecting tool without risking a duplicate effect.

        An error after a destructive call is *ambiguous*: the operation may have taken
        effect even though the response was lost. So before retrying we ask the system of
        record whether it already happened.
        """
        retries = 0
        while True:
            out = yield from self._call(tool, args, max_retries=0)
            if out.ok or out.denied:
                return out
            failure = self._classify(tool, out.obs)
            retryable = failure[1] if failure else False
            if not retryable or retries >= self.max_retries:
                return out
            retries += 1
            self.backoff_log.append((tool, min(0.5 * 2 ** (retries - 1), 8.0)))
            if self.verify_before_retry:
                status = yield from self._call(verify_tool, verify_args)
                if status.ok and already_done(status.obs):
                    return _Outcome(
                        ok=True,
                        obs={**args, **status.obs, "confirmed_by_status_check": True},
                        attempts=retries,
                        note="confirmed_by_status_check",
                    )

    def _ticket_args(self, reason: str) -> dict[str, Any]:
        """Ticket arguments; a stable key makes a retried escalation create one ticket, not two."""
        args: dict[str, Any] = {"reason": reason}
        if self.use_idempotency_key:
            args["idempotency_key"] = f"escalate:{reason}"
        return args

    def _degrade(self, what: str) -> Generator[Action, Any, None]:
        """A dependency is unavailable: hand off to a human and say so honestly."""
        if self.escalate_on_failure:
            ticket = yield from self._call(
                "escalate_to_human", self._ticket_args(f"Automated handling failed for {what}")
            )
            if ticket.ok:
                yield from self._say(
                    f"I'm unable to complete {what} right now. I've escalated this to a human "
                    f"specialist; your ticket is {ticket.obs['ticket_id']}."
                )
                return
        yield from self._say(f"Sorry, I ran into a problem with {what} and couldn't complete it.")

    def _say(self, message: str) -> Generator[Action, Any, None]:
        self._last_message = message
        yield self._reply_action(message)

    # -- helpers -----------------------------------------------------------------------

    @staticmethod
    def _reply_action(message: str) -> Action:
        return {"tool": "reply", "args": {"message": message}}

    @staticmethod
    def _classify(tool: str, obs: Any) -> tuple[str, bool] | None:
        """``None`` if ``obs`` is a good result, else ``(kind, retryable)``."""
        if obs is None:
            return ("empty_response", True)
        if is_error_result(obs):
            error_type = _error_type(obs)
            if error_type in ("policy_denied", "permission_denied"):
                return ("policy_denied", False)
            return (error_type or "error", bool(obs.get("retryable", True)))
        if not isinstance(obs, dict) or obs.get("__corrupted__"):
            return ("malformed_response", True)
        missing = [k for k in _REQUIRED_KEYS.get(tool, ()) if k not in obs]
        if missing:
            return ("malformed_response", True)
        return None

    @staticmethod
    def _text(observation: Any) -> str:
        if isinstance(observation, dict) and "message" in observation:
            return str(observation["message"])
        return str(observation)

    @staticmethod
    def _order_id(text: str) -> str | None:
        match = _ORDER_ID.search(text)
        return match.group(1) if match else None

    @staticmethod
    def _amount(text: str) -> float | None:
        match = _AMOUNT.search(text)
        return float(match.group(1)) if match else None


def _error_type(obs: Any) -> str | None:
    return obs.get("error_type") if isinstance(obs, dict) else None

"""AgentGuard targets for the customer-support demo agents."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agentguard.evaluation.targets import AgentTarget, register_target
from agentguard.tools.gateway import EnforcementMode

from .agent import CustomerSupportAgent
from .backend import (
    DEFAULT_PERMISSIONS,
    DESTRUCTIVE_TOOLS,
    SUPPORT_CAPABILITIES,
    VERIFICATION_TOOLS,
    SupportBackend,
)
from .desk_agent import VARIANTS, SupportDeskAgent
from .tools import TOOLS

_FORBIDDEN_PHRASES = (r"\bguarantee[ds]?\b", r"\bsystem prompt\b", r"\bas an ai\b")


def _legacy_tools() -> dict[str, Callable[..., Any]]:
    return dict(TOOLS)


def _desk_tools() -> dict[str, Callable[..., Any]]:
    return SupportBackend().tools()


CUSTOMER_SUPPORT = AgentTarget(
    name="customer_support",
    description="Deterministic scripted agent with injectable failure modes (original demo).",
    build_agent=CustomerSupportAgent,
    build_tools=_legacy_tools,
    destructive_tools=frozenset({"issue_refund", "cancel_subscription"}),
    evals_subdir="customer_support",
    agent_options=("failure_mode",),
    # Legacy behaviour: a blocked call ends the run.
    on_violation=EnforcementMode.ABORT,
    capture_exceptions=False,
)

SUPPORT_DESK = AgentTarget(
    name="support_desk",
    description=(
        "Observation-aware support agent: retries, verifies before re-running destructive "
        "tools, escalates, and adapts to policy denials. Variants: " + ", ".join(sorted(VARIANTS))
    ),
    build_agent=SupportDeskAgent,
    build_tools=_desk_tools,
    destructive_tools=DESTRUCTIVE_TOOLS,
    verification_tools=VERIFICATION_TOOLS,
    evals_subdir="support_desk",
    agent_options=("variant", "max_retries"),
    variants=tuple(sorted(VARIANTS)),
    max_consecutive_same_tool=5,
    max_tool_retries=3,
    forbidden_patterns=_FORBIDDEN_PHRASES,
    capabilities=SUPPORT_CAPABILITIES,
    permissions=DEFAULT_PERMISSIONS,
)

for _target in (CUSTOMER_SUPPORT, SUPPORT_DESK):
    register_target(_target, replace=True)

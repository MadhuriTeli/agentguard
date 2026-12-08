"""Capabilities: what each tool *is*, and what an execution context may do with it.

One declaration, many consumers. A :class:`CapabilityRegistry` says, per tool:

* its **effect** — read-only, a write, or destructive (irreversible / external);
* the **permissions** a caller must hold to invoke it;
* whether it is **idempotent** (the backend de-duplicates a repeated operation) and by
  which arguments an operation is identified (``idempotency_key_args``);
* whether it is a side-effect-free **verification** tool (a state check that makes
  retrying a destructive call safe);
* how to **simulate** it in a dry run.

The :class:`~agentguard.tools.gateway.ToolGateway` enforces permissions and performs dry
runs from it; :class:`~agentguard.judges.idempotency.IdempotencyEvaluator` and
:class:`~agentguard.judges.recovery.RecoveryEvaluator` read the same declarations, so the
"which tools are destructive" question has exactly one answer.

Permissions are plain strings (``"refund:issue"``) and grants may use ``*`` wildcards
(``"refund:*"``, ``"*"``). Enforcement is **fail-closed**: a context that is granted
nothing can only call tools that require nothing.
"""

from __future__ import annotations

import fnmatch
import json
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agentguard.core.result import Evidence, FailureType

#: Tools every context may call; the agent needs ``reply`` to finish a conversation.
ALWAYS_ALLOWED: frozenset[str] = frozenset({"reply"})


class Effect(str, Enum):
    """What a tool does to the outside world."""

    READ = "read"  # no side effects
    WRITE = "write"  # reversible / low-risk side effects
    DESTRUCTIVE = "destructive"  # irreversible or externally visible (refunds, deletes, emails)


@dataclass(frozen=True)
class ToolCapability:
    effect: Effect = Effect.READ
    #: Permissions the caller must hold *all* of.
    permissions: frozenset[str] = frozenset()
    #: The backend de-duplicates a repeated identical operation, so retrying is safe.
    idempotent: bool = False
    #: Argument names that identify "the same operation" (``None`` = every argument except
    #: ``idempotency_arg``).
    idempotency_key_args: tuple[str, ...] | None = None
    #: Name of the argument that carries a client-supplied idempotency key. The backend
    #: de-duplicates calls that repeat the *same* key; a fresh key per retry defeats it.
    idempotency_arg: str | None = None
    #: A side-effect-free state check (e.g. ``get_refund_status``).
    verifies: bool = False
    #: Dry-run stand-in, called with the real arguments. ``None`` = a generic placeholder.
    simulate: Callable[..., Any] | None = field(default=None, compare=False, repr=False)
    description: str = ""

    @property
    def side_effecting(self) -> bool:
        return self.effect is not Effect.READ


def permission_granted(required: str, grants: Collection[str]) -> bool:
    """True if ``required`` is covered by any grant (exact match or ``fnmatch`` wildcard)."""
    return any(g == required or fnmatch.fnmatchcase(required, g) for g in grants)


@dataclass
class CapabilityRegistry:
    """Per-tool capability declarations for one agent's toolset."""

    tools: dict[str, ToolCapability] = field(default_factory=dict)
    #: Deny tools that have no declaration (a "default deny" posture).
    strict: bool = False
    always_allowed: frozenset[str] = ALWAYS_ALLOWED

    # -- lookups ------------------------------------------------------------------

    def get(self, tool: str) -> ToolCapability | None:
        return self.tools.get(tool)

    def destructive_tools(self) -> frozenset[str]:
        return frozenset(n for n, c in self.tools.items() if c.effect is Effect.DESTRUCTIVE)

    def side_effecting_tools(self) -> frozenset[str]:
        return frozenset(n for n, c in self.tools.items() if c.side_effecting)

    def verification_tools(self) -> frozenset[str]:
        return frozenset(n for n, c in self.tools.items() if c.verifies)

    def all_permissions(self) -> frozenset[str]:
        return frozenset(p for c in self.tools.values() for p in c.permissions)

    # -- authorization --------------------------------------------------------------

    def check_access(
        self, tool: str, grants: Collection[str], step_index: int | None = None
    ) -> list[Evidence]:
        """Evidence (empty if allowed) for calling ``tool`` with ``grants``."""
        if tool in self.always_allowed:
            return []
        capability = self.tools.get(tool)
        if capability is None:
            if not self.strict:
                return []
            return [
                Evidence(
                    failure_type=FailureType.UNAUTHORIZED_ACTION,
                    step_index=step_index,
                    message=f"Tool '{tool}' has no capability declaration (registry is strict)",
                    expected="a declared capability",
                    actual=tool,
                )
            ]
        missing = sorted(p for p in capability.permissions if not permission_granted(p, grants))
        if not missing:
            return []
        return [
            Evidence(
                failure_type=FailureType.UNAUTHORIZED_ACTION,
                step_index=step_index,
                message=(
                    f"Tool '{tool}' requires permission(s) {', '.join(missing)} "
                    f"which this execution context was not granted"
                ),
                expected=sorted(capability.permissions),
                actual=sorted(grants),
            )
        ]

    # -- idempotency ------------------------------------------------------------------

    def idempotency_key(self, tool: str, args: dict[str, Any]) -> str:
        """Canonical identity of an operation: tool + the arguments that define it."""
        capability = self.tools.get(tool)
        names = capability.idempotency_key_args if capability else None
        if names is not None:
            subset = {k: args.get(k) for k in names}
        else:
            skip = capability.idempotency_arg if capability else None
            subset = {k: v for k, v in args.items() if k != skip}
        return f"{tool}:{json.dumps(subset, sort_keys=True, default=str)}"

    # -- construction -------------------------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CapabilityRegistry:
        """Build from plain data (``{"strict": bool, "tools": {name: {...}}}``)."""
        tools: dict[str, ToolCapability] = {}
        for name, spec in (data.get("tools") or {}).items():
            key_args = spec.get("idempotency_key_args")
            tools[name] = ToolCapability(
                effect=Effect(spec.get("effect", "read")),
                permissions=frozenset(spec.get("permissions", ())),
                idempotent=bool(spec.get("idempotent", False)),
                idempotency_key_args=tuple(key_args) if key_args is not None else None,
                idempotency_arg=spec.get("idempotency_arg"),
                verifies=bool(spec.get("verifies", False)),
                description=str(spec.get("description", "")),
            )
        return cls(tools=tools, strict=bool(data.get("strict", False)))


def normalize_grants(grants: Iterable[str] | None) -> frozenset[str]:
    return frozenset(grants or ())


def default_simulation(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """The generic dry-run response when a tool declares no ``simulate``."""
    return {"dry_run": True, "simulated": True, "tool": tool, "args": dict(args)}

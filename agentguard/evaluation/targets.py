"""Agent targets: how AgentGuard builds an agent, its tools and its evaluators.

A *target* bundles everything needed to run suites against one agent under test:
a factory for fresh agent instances, a factory for fresh tools (so stateful
backends never leak between cases), and the domain knowledge evaluators need
(which tools are destructive, which merely verify state).

Built-in targets are registered lazily; third-party packages can expose their own
through the ``agentguard.targets`` entry-point group or :func:`register_target`.
Any ``module:Class`` path also works ad hoc via :func:`target_from_path`.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

from agentguard.core.scenario import stop_after_tool
from agentguard.tools.capabilities import CapabilityRegistry
from agentguard.tools.gateway import EnforcementMode

ToolsFactory = Callable[[], dict[str, Callable[..., Any]]]
AgentFactory = Callable[..., Any]


class TargetError(LookupError):
    """Raised when an agent target cannot be resolved."""


@dataclass(frozen=True)
class AgentTarget:
    name: str
    build_agent: AgentFactory
    build_tools: ToolsFactory
    description: str = ""
    # Side-effecting tools: retrying them after an ambiguous failure is dangerous.
    destructive_tools: frozenset[str] = frozenset()
    # Side-effect-free state checks that make a retry of a destructive tool safe.
    verification_tools: frozenset[str] = frozenset()
    # Conventional location of this target's eval suites, relative to the evals root.
    evals_subdir: str | None = None
    on_violation: EnforcementMode = EnforcementMode.DENY
    capture_exceptions: bool = True
    is_done: Callable[..., bool] = field(default_factory=stop_after_tool)
    # Free-form option names this target's agent factory understands (for --help / validation).
    agent_options: tuple[str, ...] = ()
    # Named behaviours selectable with ``--variant`` (e.g. deliberately flawed builds).
    variants: tuple[str, ...] = ()
    # Evaluator tuning that must agree with how the agent is *supposed* to behave:
    # an agent that legitimately retries a flaky tool 3 times must not trip the loop detector.
    max_consecutive_same_tool: int = 3
    max_tool_retries: int = 2
    forbidden_patterns: tuple[str, ...] = ()
    # ``module:DICT`` the tools came from (ad-hoc targets only); recorded so replay can rebuild them.
    tools_path: str | None = None
    # What each tool *is* (effect, permissions, idempotency). Optional; when present the same
    # declaration drives permission enforcement, dry-run, idempotency checks and the
    # destructive/verification tool sets below.
    capabilities: CapabilityRegistry | None = None
    # Grants held by default; an eval case (``permissions``) or ``--grant`` can override them.
    permissions: frozenset[str] = frozenset()

    @property
    def all_destructive_tools(self) -> frozenset[str]:
        extra = self.capabilities.destructive_tools() if self.capabilities else frozenset()
        return self.destructive_tools | extra

    @property
    def all_verification_tools(self) -> frozenset[str]:
        extra = self.capabilities.verification_tools() if self.capabilities else frozenset()
        return self.verification_tools | extra


_REGISTRY: dict[str, AgentTarget] = {}
_BUILTIN_MODULES: dict[str, str] = {
    "customer_support": "agentguard.samples.customer_support.target",
    "support_desk": "agentguard.samples.customer_support.target",
}


def register_target(target: AgentTarget, *, replace: bool = False) -> None:
    if target.name in _REGISTRY and not replace:
        raise ValueError(f"Target {target.name!r} is already registered")
    _REGISTRY[target.name] = target


def target_from_path(agent_path: str, tools_path: str | None = None) -> AgentTarget:
    """Build an ad-hoc target from ``module:Class`` (+ optional ``module:TOOLS``)."""
    module_path, _, attr = agent_path.partition(":")
    if not attr:
        raise TargetError(f"Expected 'module:Class', got {agent_path!r}")
    try:
        factory = getattr(importlib.import_module(module_path), attr)
    except (ImportError, AttributeError) as exc:
        raise TargetError(f"Cannot import agent {agent_path!r}: {exc}") from exc

    tools_obj: dict[str, Callable[..., Any]] = {}
    if tools_path:
        tmod, _, tattr = tools_path.partition(":")
        try:
            tools_obj = getattr(importlib.import_module(tmod), tattr)
        except (ImportError, AttributeError) as exc:
            raise TargetError(f"Cannot import tools {tools_path!r}: {exc}") from exc

    def build_tools() -> dict[str, Callable[..., Any]]:
        return {"reply": lambda **kwargs: kwargs, **tools_obj}

    return AgentTarget(
        name=agent_path,
        build_agent=factory if isinstance(factory, type) else (lambda **_: factory),
        build_tools=build_tools,
        description=f"ad-hoc target for {agent_path}",
        tools_path=tools_path,
    )


def get_target(name: str, tools_path: str | None = None) -> AgentTarget:
    """Resolve a registered name, an entry-point name, or a ``module:Class`` path."""
    if ":" in name:
        return target_from_path(name, tools_path)
    if name in _REGISTRY:
        return _REGISTRY[name]
    if name in _BUILTIN_MODULES:
        importlib.import_module(_BUILTIN_MODULES[name])
        if name in _REGISTRY:
            return _REGISTRY[name]
    for entry_point in metadata.entry_points(group="agentguard.targets"):
        if entry_point.name == name:
            loaded = entry_point.load()
            target: AgentTarget = (
                loaded() if callable(loaded) and not isinstance(loaded, AgentTarget) else loaded
            )
            register_target(target, replace=True)
            return target
    raise TargetError(f"Unknown agent target {name!r}. Known: {', '.join(list_targets())}")


def list_targets() -> list[str]:
    return sorted(set(_REGISTRY) | set(_BUILTIN_MODULES))

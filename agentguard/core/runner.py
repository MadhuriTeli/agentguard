"""Backwards-compatible home of :class:`Scenario`.

The original ``Runner`` class that lived here never had a working tool-execution
layer; :class:`~agentguard.core.harness.Harness` (which runs every call through the
:class:`~agentguard.tools.gateway.ToolGateway`) fully replaces it.
"""

from agentguard.core.scenario import Scenario

__all__ = ["Scenario"]

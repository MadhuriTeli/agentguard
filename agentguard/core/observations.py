"""Conventions for tool observations.

AgentGuard has one convention for "this tool call failed": the observation
is a ``dict`` containing an ``"error"`` key. Chaos faults produce it, the
gateway synthesizes it for policy denials and (optionally) for raised
exceptions, and evaluators read it. Keeping the shape in one module means
the producers and consumers cannot drift apart.
"""

from __future__ import annotations

from typing import Any

ERROR_KEY = "error"


def is_error_result(observation: Any) -> bool:
    """True if ``observation`` follows the error-observation convention."""
    return isinstance(observation, dict) and ERROR_KEY in observation


CORRUPTED_KEY = "__corrupted__"


def is_failed_observation(observation: Any) -> bool:
    """True if a tool call should be considered *not successful*.

    That is an error observation, an empty (``None``) response, or a payload flagged as
    corrupted by chaos. Used identically by the live gateway and the post-hoc validator,
    so "the prerequisite succeeded" can never mean two different things.
    """
    if observation is None or is_error_result(observation):
        return True
    return isinstance(observation, dict) and bool(observation.get(CORRUPTED_KEY))


def error_observation(
    message: str,
    *,
    error_type: str,
    retryable: bool,
    **extra: Any,
) -> dict[str, Any]:
    """Build a structured error observation.

    ``retryable`` is a hint a well-behaved agent can use: transient faults
    (timeouts, rate limits, 5xx) are retryable; policy denials are not.
    """
    return {ERROR_KEY: message, "error_type": error_type, "retryable": retryable, **extra}


def is_retryable(observation: Any) -> bool:
    """Whether an error observation says retrying might help.

    Errors that do not declare ``retryable`` (e.g. the legacy
    ``{"error": "Simulated tool failure"}`` shape) are treated as retryable:
    an unclassified failure is more likely transient than permanent.
    """
    if not is_error_result(observation):
        return False
    return bool(observation.get("retryable", True))

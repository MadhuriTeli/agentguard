"""Redact secrets from data before it is persisted.

Trajectories capture whatever flows through tools: API keys in headers, bearer
tokens in error messages, and so on. A run database is long-lived and shared
(dashboards, CI artifacts), so credentials are scrubbed on the way in. Redaction is
applied to the *persisted copy only*; evaluation always sees the original data.
"""

from __future__ import annotations

import re
from typing import Any

REDACTED = "[REDACTED]"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),  # OpenAI/Anthropic-style API keys
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access key id
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),  # GitHub tokens
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"),  # bearer tokens
    re.compile(r"(?i)(api[_-]?key|secret|password|passwd|token)(\s*[=:]\s*)[^\s,;'\"}]{6,}"),
)
_SENSITIVE_KEYS = re.compile(r"(?i)^(api[_-]?key|secret|password|passwd|authorization|token)$")


def redact_string(value: str) -> str:
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 2:
            value = pattern.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", value)
        else:
            value = pattern.sub(REDACTED, value)
    return value


def redact(value: Any) -> Any:
    """Recursively scrub secrets from JSON-like data (returns a new structure)."""
    if isinstance(value, str):
        return redact_string(value)
    if isinstance(value, dict):
        return {
            k: (REDACTED if isinstance(k, str) and _SENSITIVE_KEYS.match(k) else redact(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value

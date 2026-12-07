"""JSON-safe conversion helpers shared by every (de)serializable type.

Trajectories carry arbitrary tool arguments and observations. To persist
them (SQLite, JSON reports, the dashboard API) we need a deterministic,
lossless-enough conversion that never raises on odd values: unknown
objects degrade to their ``repr`` rather than crashing a run that has
already finished and is only being recorded.
"""

from __future__ import annotations

import dataclasses
import math
from enum import Enum
from typing import Any

_MAX_DEPTH = 32


def to_jsonable(value: Any, _depth: int = 0) -> Any:
    """Recursively convert ``value`` into something ``json.dumps`` accepts."""
    if _depth > _MAX_DEPTH:
        return "<max depth exceeded>"
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        # NaN / inf are not valid JSON; keep them representable as strings.
        if math.isnan(value) or math.isinf(value):
            return str(value)
        return value
    if isinstance(value, Enum):
        return to_jsonable(value.value, _depth + 1)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v, _depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((to_jsonable(v, _depth + 1) for v in value), key=repr)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: to_jsonable(getattr(value, f.name), _depth + 1)
            for f in dataclasses.fields(value)
        }
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return to_jsonable(model_dump(), _depth + 1)
    return repr(value)

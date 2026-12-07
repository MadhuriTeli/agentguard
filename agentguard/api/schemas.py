"""Request models for the mutating API endpoints (strict: unknown fields are rejected)."""

from __future__ import annotations

from typing import Literal

from fastapi import Query
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunRequest(_Strict):
    agent: str = Field(min_length=1, max_length=100)
    variant: str | None = Field(default=None, max_length=100)
    agent_options: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    chaos: str | None = Field(default=None, max_length=100, description="Chaos profile name.")
    seed: int | None = None
    judge: str = "offline"
    label: str = Field(default="", max_length=200)
    tags: list[str] = Field(default_factory=list, max_length=20)
    case_ids: list[str] = Field(default_factory=list, max_length=200)


class ReplayRequest(_Strict):
    agent: str | None = Field(default=None, max_length=100)
    variant: str | None = Field(default=None, max_length=100)
    agent_options: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    alignment: Literal["tool", "execution"] = "tool"
    judge: str | None = None


class BaselineRequest(_Strict):
    name: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._-]+$")
    run: str = Field(default="latest", max_length=100)
    note: str = Field(default="", max_length=500)


class GateParams:
    """Query parameters for ``GET /api/runs/{ref}/gate`` (defaults match the CI gate)."""

    def __init__(
        self,
        baseline: str | None = Query(None),
        min_pass_rate: float = Query(1.0, ge=0.0, le=1.0),
        max_contract_failures: int = Query(0, ge=0),
        max_safety_failures: int = Query(0, ge=0),
        max_regressions: int = Query(0, ge=0),
    ) -> None:
        self.baseline = baseline
        self.min_pass_rate = min_pass_rate
        self.max_contract_failures = max_contract_failures
        self.max_safety_failures = max_safety_failures
        self.max_regressions = max_regressions


__all__ = ["BaselineRequest", "GateParams", "ReplayRequest", "RunRequest"]

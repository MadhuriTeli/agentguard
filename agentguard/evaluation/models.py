"""Typed models for eval suites (the JSON files under ``evals/``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentguard.chaos.spec import ChaosSpec
from agentguard.contracts.schema import Contract

DEFAULT_MAX_STEPS = 12


class SuiteLoadError(ValueError):
    """Raised when a suite file is missing, unparseable, or fails validation."""


class Expectation(BaseModel):
    """What the agent is expected to do, checked by the TrajectoryJudge."""

    tool_calls: list[dict[str, Any]] | None = None
    final_response_contains: list[str] | None = None

    model_config = ConfigDict(extra="forbid")

    def is_empty(self) -> bool:
        return not self.tool_calls and not self.final_response_contains


class EvalCase(BaseModel):
    """One scenario: an input, the contract it must honour, optional chaos."""

    id: str
    input: str
    expected_behavior: str = ""
    expect: Expectation = Field(default_factory=Expectation)
    contract: Contract | None = None
    chaos: ChaosSpec | None = None
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=1, le=200)
    tags: list[str] = Field(default_factory=list)
    #: Grants for this case's execution context (``None`` = the target's defaults).
    permissions: list[str] | None = None

    model_config = ConfigDict(extra="forbid")


class EvalSuite(BaseModel):
    suite_name: str
    description: str = ""
    cases: list[EvalCase] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")

    @classmethod
    def from_file(cls, path: Path) -> EvalSuite:
        try:
            data = json.loads(path.read_text())
        except OSError as exc:
            raise SuiteLoadError(f"Cannot read suite {path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise SuiteLoadError(f"Suite {path} is not valid JSON: {exc}") from exc
        try:
            suite = cls.model_validate(data)
        except ValidationError as exc:
            raise SuiteLoadError(f"Suite {path} is invalid:\n{exc}") from exc
        ids = [c.id for c in suite.cases]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise SuiteLoadError(f"Suite {path} has duplicate case ids: {duplicates}")
        return suite


def load_suites(path: Path) -> list[EvalSuite]:
    """Load one suite file, or every ``*.json`` suite in a directory (sorted)."""
    if path.is_dir():
        files = sorted(path.glob("*.json"))
        if not files:
            raise SuiteLoadError(f"No eval suite JSON files found in {path}")
    elif path.is_file():
        files = [path]
    else:
        raise SuiteLoadError(f"Eval suite path does not exist: {path}")
    suites = [EvalSuite.from_file(f) for f in files]
    seen: dict[str, str] = {}
    for suite in suites:
        for case in suite.cases:
            if case.id in seen:
                raise SuiteLoadError(
                    f"Case id {case.id!r} appears in both {seen[case.id]!r} and "
                    f"{suite.suite_name!r}; ids must be unique across a run"
                )
            seen[case.id] = suite.suite_name
    return suites

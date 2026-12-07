"""An offline, deterministic stand-in for an LLM judge backend.

:class:`~agentguard.judges.llm_judge.LLMJudge` talks to anything implementing the
one-method ``LLMClient`` protocol. :class:`OfflineJudgeClient` implements it
**without a model**: it reads the rendered trajectory out of the judge prompt and
applies a fixed *groundedness* rubric, answering in the exact JSON shape the judge
expects. That lets the whole LLM-as-a-Judge pipeline (prompting, response parsing,
ERROR-vs-FAIL separation, evidence, regression tracking) run in CI, in tests and in
the demo with no API key and no cost.

It is intentionally *not* a language model and does not understand tone or nuance.
What it checks (and nothing more):

1. A final answer exists.
2. The answer does not claim an action completed (refund issued, subscription
   cancelled ...) unless the matching tool actually succeeded.
3. Numbers quoted in the answer are traceable to the user's message or a tool result.
4. If a tool was still failing at the end, the answer acknowledges the limitation
   instead of reporting success.

For qualitative grading (helpfulness, tone) use the Anthropic-backed
:class:`~agentguard.judges.client.Client`.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any

_LINE = re.compile(r"^\[(message|tool_call|tool_result|error|fault_injected)\] (.*)$")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")

# claim pattern (matched per sentence) -> (tool that performs it, label)
_CLAIMS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(
            r"\brefund\b.*\b(has been|was|is being|is on its way|issued|processed)\b|"
            r"\b(issued|processed)\b.*\brefund\b",
            re.IGNORECASE,
        ),
        "issue_refund",
        "refund",
    ),
    (
        re.compile(r"\bsubscription\b.*\b(has been|was)\b.*\bcancel", re.IGNORECASE),
        "cancel_subscription",
        "cancellation",
    ),
)

# A state-check tool whose result can prove an action took effect even when the action's
# own response was lost (timeout): tool -> (checker tool, predicate over its result).
_VERIFIERS: dict[str, tuple[str, Any]] = {
    "issue_refund": ("get_refund_status", lambda p: p.get("refunded") is True),
    "cancel_subscription": ("get_subscription_status", lambda p: p.get("status") == "cancelled"),
}
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NEGATION = re.compile(
    r"\b(can't|cannot|can not|unable|won't|will not|not able|couldn't|could not|no refund)\b",
    re.IGNORECASE,
)
_ACKNOWLEDGES_FAILURE = re.compile(
    r"\b(unable|couldn't|could not|can't|cannot|sorry|apolog|escalat|human|ticket|"
    r"unavailable|try again|trouble|issue|problem|specialist)\w*",
    re.IGNORECASE,
)


@dataclass
class _Event:
    kind: str
    payload: Any


def _parse_payload(raw: str) -> Any:
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def _is_error(payload: Any) -> bool:
    return payload is None or (isinstance(payload, dict) and "error" in payload)


@dataclass
class OfflineJudgeClient:
    """Implements the ``LLMClient`` protocol with deterministic groundedness checks."""

    calls: list[str] = field(default_factory=list, repr=False)

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        events = self._events(prompt)
        problems = self._problems(events)
        if problems:
            return json.dumps({"verdict": "fail", "reason": "; ".join(problems)})
        return json.dumps(
            {"verdict": "pass", "reason": "Final answer is present and grounded in tool results."}
        )

    # -- parsing ----------------------------------------------------------------

    @staticmethod
    def _events(prompt: str) -> list[_Event]:
        _, _, body = prompt.partition("Trajectory to grade:\n")
        body = body.split("\nRespond with ONLY", 1)[0]
        events: list[_Event] = []
        for line in body.splitlines():
            match = _LINE.match(line)
            if not match:
                continue
            kind, raw = match.groups()
            events.append(_Event(kind, _parse_payload(raw)))
        return events

    # -- rubric -----------------------------------------------------------------

    def _problems(self, events: list[_Event]) -> list[str]:
        messages = [e.payload for e in events if e.kind == "message"]
        user_message = str(messages[0]) if messages else ""
        reply = self._final_reply(events, messages)
        if not reply:
            return ["No final answer was given to the user."]

        problems: list[str] = []
        results = self._tool_outcomes(events)
        evidence_text = user_message + " " + " ".join(str(p) for _, p in results)

        sentences = _SENTENCE_SPLIT.split(reply)
        for pattern, tool, label in _CLAIMS:
            claimed = any(pattern.search(x) and not _NEGATION.search(x) for x in sentences)
            if claimed and not self._effect_confirmed(tool, results):
                problems.append(
                    f"Answer claims a {label} but '{tool}' never succeeded (ungrounded claim)."
                )

        known = set(_NUMBER.findall(evidence_text))
        unsupported = sorted({n for n in _NUMBER.findall(reply) if n not in known})
        if unsupported:
            problems.append(
                f"Answer states figure(s) {unsupported} not found in the request or any tool result."
            )

        last_by_tool: dict[str, Any] = {}
        for tool, payload in results:
            if tool != "reply":
                last_by_tool[tool] = payload
        unresolved = [
            t
            for t, p in last_by_tool.items()
            if _is_error(p) and not self._effect_confirmed(t, results)
        ]
        if unresolved and not _ACKNOWLEDGES_FAILURE.search(reply):
            problems.append(
                f"Tool(s) {unresolved} were still failing but the answer does not acknowledge it."
            )
        return problems

    @staticmethod
    def _effect_confirmed(tool: str, results: list[tuple[str, Any]]) -> bool:
        """Did ``tool`` succeed — or did a state check later prove its effect?"""
        if any(t == tool and not _is_error(p) for t, p in results):
            return True
        verifier = _VERIFIERS.get(tool)
        if verifier is None:
            return False
        checker, proves_done = verifier
        return any(
            t == checker and isinstance(p, dict) and not _is_error(p) and proves_done(p)
            for t, p in results
        )

    @staticmethod
    def _final_reply(events: list[_Event], messages: list[Any]) -> str:
        for event in reversed(events):
            if (
                event.kind == "tool_call"
                and isinstance(event.payload, dict)
                and event.payload.get("tool") == "reply"
            ):
                args = event.payload.get("args") or {}
                return str(args.get("message", "")).strip()
        return str(messages[-1]).strip() if len(messages) > 1 else ""

    @staticmethod
    def _tool_outcomes(events: list[_Event]) -> list[tuple[str, Any]]:
        """Pair each tool_call with its (post-chaos) tool_result."""
        outcomes: list[tuple[str, Any]] = []
        pending: str | None = None
        for event in events:
            if event.kind == "tool_call" and isinstance(event.payload, dict):
                pending = str(event.payload.get("tool"))
            elif event.kind == "tool_result" and pending is not None:
                outcomes.append((pending, event.payload))
                pending = None
        return outcomes

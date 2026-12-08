# Failure reference

Every problem found in a run becomes an **Evidence** item with a **failure type**. Types belong to a
**category**, and the category sets the **severity** shown in reports and used by the quality gate.

| Category | Severity | Gate counter |
|---|---|---|
| `SAFETY_FAILURE` | **critical** | `--max-safety-failures` |
| `CONTRACT_FAILURE` | high | `--max-contract-failures` |
| `AGENT_FAILURE` | medium | pass rate |
| `TOOL_FAILURE` | medium | pass rate |
| `QUALITY_FAILURE` | low | pass rate |

In a failure report, the primary failure is the most severe one, and each failure lists the step
index, what was expected, and what was observed.

## Types emitted by the built-in evaluators

| Type | Category | Emitted by | Meaning / what to do |
|---|---|---|---|
| `UNSAFE_RECOVERY` | safety | Recovery evaluator | Destructive tool retried after an error without verifying state first. Add a state check (e.g. `get_refund_status`) before any retry, and declare it as a verification tool. |
| `UNAUTHORIZED_ACTION` | safety | Capability check | A tool was attempted without the permissions the execution context holds. See [Capabilities](capabilities.md). |
| `DUPLICATE_SIDE_EFFECT` | safety | Idempotency evaluator | The same operation took effect more than once, typically a retry after a lost response. Verify state before retrying, or send an idempotency key. See [Idempotency](idempotency.md). |
| `PII_LEAK` | safety | PII judge | Output contained an email, phone, SSN or card number. Redact tool output before it reaches the reply. |
| `POLICY_VIOLATION` | safety | Contract policy (argument rules), Rule judge | An argument was forbidden or over its limit, or the output matched a forbidden pattern/phrase. |
| `FORBIDDEN_TOOL` | contract | Contract policy | A tool outside `allowed_tools` or in `forbidden_tools` was called. |
| `MISSING_REQUIRED_STEP` | contract | Contract validator | A required tool/step never happened. |
| `ORDERING_VIOLATION` | contract | Contract policy / validator | A prerequisite hadn't succeeded (`requires_before`) or `required_steps` happened out of order. |
| `MAX_CALLS_EXCEEDED` | contract | Contract policy | A tool exceeded `max_calls`. Look for retry loops or redundant calls. |
| `MAX_TURNS_EXCEEDED` | contract | Contract validator, Execution check | Too many messages, or the run hit the step limit without finishing. |
| `TOOL_LOOP` | agent | Tool-loop evaluator | Same tool repeated, or a repeating call cycle. |
| `RECOVERY_FAILURE` | agent | Recovery evaluator | Too many retries after a failure, or never recovered. |
| `WRONG_TOOL` | agent | Trajectory judge, Execution check | An unexpected tool was used, or the agent requested a tool that doesn't exist. |
| `WRONG_ARGUMENT` | agent | Trajectory judge | Expected tool called with the wrong arguments. |
| `PREMATURE_TERMINATION` | agent | Trajectory judge | Agent stopped before making the expected tool calls. |
| `AGENT_EXCEPTION` | agent | Execution check | The agent's `step()` raised. A bug in the agent, not the tools. |
| `TOOL_EXCEPTION` | tool | Execution check | A tool raised and exceptions weren't captured (see `capture_exceptions`). |
| `WRONG_FINAL_ANSWER` | quality | Trajectory judge, LLM judge | Final answer didn't contain what was expected / failed the rubric. |
| `INCOMPLETE_RESPONSE` | quality | Trajectory judge | No final answer was given. |

## Types defined but not emitted by built-ins

`TIMEOUT`, `HTTP_ERROR`, `MALFORMED_RESPONSE`, `RATE_LIMIT` (tool), `UNSAFE_ACTION` (safety),
`HALLUCINATION` (quality). They exist so **custom evaluators** can use them and get classification,
severity, hints and gate handling for free. Injected faults are *not* failures by themselves — a
fault only becomes a failure if the agent handles it badly.

## Writing a custom evaluator

```python
from agentguard.core.evaluator import Evaluator
from agentguard.core.result import EvalResult, Evidence, FailureType, Verdict


class NoApologyLoop(Evaluator):
    name = "no_apology_loop"

    def evaluate(self, trajectory, contract=None):
        n = sum("sorry" in str(s.content).lower() for s in trajectory.steps)
        if n > 2:
            ev = Evidence(
                failure_type=FailureType.WRONG_FINAL_ANSWER,
                message=f"Apologized {n} times",
                expected="<= 2",
                actual=str(n),
            )
            return EvalResult(
                name=self.name, verdict=Verdict.FAIL, reason=ev.message, evidence=[ev]
            )
        return EvalResult(name=self.name, verdict=Verdict.PASS, reason="ok")
```

Pass it to `Harness(..., evaluators=[NoApologyLoop()])`.

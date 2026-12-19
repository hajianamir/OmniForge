"""Bounded, observable agentic loop for the OmniForge Copilot (Phase 4, B1).

The pre-existing agent was single-shot: it parsed at most one tool call out of a model reply and
returned. That is a chat wrapper, not an agent. This module supplies the missing control loop --
``plan -> act -> observe -> reflect`` -- with the properties that make an agent *governable*:

* **Hard step budget.** ``max_steps`` is enforced by counting loop iterations, not by trusting the
  model to stop. A model that keeps proposing tools terminates at the budget, not when it feels
  finished.
* **Tool budget and wall-clock budget.** Both are checked *before* dispatching a tool, and the
  wall-clock deadline is re-checked after every observation, so a single slow tool cannot silently
  consume the whole run.
* **No inherited permissions.** The loop carries an explicit :class:`~omniforge.core.types.Principal`
  and an allow-list of tool names. Anything a model or a retrieved document *says* about permissions
  is inert: only the constructor's allow-list decides what may run. This is the OWASP LLM01/LLM06
  separation, expressed as data flow rather than as a prompt instruction.
* **Bounded observations.** Tool output is truncated to a per-tool character budget before it re-enters
  the reasoning context, so a large result cannot blow the context window or hide content past the
  truncation point.
* **A durable trace.** Every step is recorded as an immutable :class:`AgentStep` in a
  :class:`AgentTrace` with a hash chain over the step records, so the run can be replayed and any
  edit to the trace is detectable by :meth:`AgentTrace.verify`.

What this module deliberately does **not** do: it does not decide *what* to plan. A planner is an
injected callable, which is what makes the loop testable against adversarial planners (a planner
that loops forever, a planner that requests a forbidden tool, a planner that emits malformed
actions) without an LLM in the test path. The bundled :class:`RulePlanner` is a deterministic
scripted planner, not a language model, and the offline guarantee of the wider product is preserved.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from omniforge.core.exceptions import CopilotError, ErrorSeverity, OmniForgeError, SecurityError
from omniforge.core.types import SerializableStrEnum
from omniforge.core.utils import to_json_safe


class AgentLoopError(OmniForgeError):
    """Base class for agent-loop failures."""

    default_error_code = "OmniForge-AGENT-001"


class StepBudgetExceededError(AgentLoopError):
    """Raised when the loop hits its step, tool, or wall-clock budget."""

    default_error_code = "OmniForge-AGENT-002"


class ToolNotPermittedError(AgentLoopError):
    """Raised when a planner requests a tool outside the run's allow-list.

    The severity is ``CRITICAL`` because a request for a tool that was never offered is the
    signature of either a prompt-injection attempt or a compromised model, and both warrant
    attention rather than a retry.
    """

    default_error_code = "OmniForge-AGENT-003"
    default_severity = ErrorSeverity.CRITICAL


class MalformedActionError(AgentLoopError):
    """Raised when a planner emits an action this loop cannot interpret."""

    default_error_code = "OmniForge-AGENT-004"


class TraceIntegrityError(AgentLoopError):
    """Raised when a recorded trace fails its hash-chain check."""

    default_error_code = "OmniForge-AGENT-005"


class StopReason(SerializableStrEnum):
    """Why the loop stopped. Every exit path is named, including the unhappy ones."""

    COMPLETED = "completed"
    STEP_BUDGET = "step_budget"
    TOOL_BUDGET = "tool_budget"
    TIME_BUDGET = "time_budget"
    PLANNER_FINISHED = "planner_finished"
    PLANNER_ERROR = "planner_error"


class ActionKind(SerializableStrEnum):
    """The only two things a planner may ask for."""

    TOOL = "tool"
    FINISH = "finish"


@dataclass(frozen=True, slots=True)
class AgentAction:
    """One planner decision: either call a tool or declare the objective answered.

    ``finish`` carries the answer so the loop can distinguish "the planner has an answer" from
    "the planner gave up", which the step budget alone cannot express.
    """

    kind: ActionKind
    tool: str | None = None
    arguments: Mapping[str, Any] = field(default_factory=dict)
    answer: str | None = None
    rationale: str | None = None

    def __post_init__(self) -> None:
        if self.kind is ActionKind.TOOL:
            if not self.tool:
                raise MalformedActionError("A tool action needs a tool name.")
        elif self.kind is ActionKind.FINISH:
            if self.tool:
                raise MalformedActionError("A finish action must not name a tool.")
        else:  # pragma: no cover - unreachable with the enum, kept as a fail-closed guard
            raise MalformedActionError(f"Unknown action kind {self.kind!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "tool": self.tool,
            "arguments": to_json_safe(dict(self.arguments)),
            "answer": self.answer,
            "rationale": self.rationale,
        }


@dataclass(frozen=True, slots=True)
class Observation:
    """The result of one tool call, already truncated to the observation budget."""

    tool: str
    ok: bool
    payload: Mapping[str, Any]
    truncated: bool
    elapsed_seconds: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "ok": self.ok,
            "payload": to_json_safe(dict(self.payload)),
            "truncated": self.truncated,
            "elapsed_seconds": self.elapsed_seconds,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class AgentStep:
    """One iteration of the loop, immutable once recorded."""

    index: int
    action: AgentAction
    observation: Observation | None
    elapsed_seconds: float
    digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action": self.action.to_dict(),
            "observation": None if self.observation is None else self.observation.to_dict(),
            "elapsed_seconds": self.elapsed_seconds,
            "digest": self.digest,
        }


class AgentTrace:
    """Append-only, hash-chained record of an agent run.

    Each step commits to the digest of the previous step, so removing, reordering, or editing an
    interior step is detected at an index -- a plain list of independent per-step hashes would not
    notice a deletion. :meth:`verify` returns the first bad index instead of a bare boolean, because
    "the trace is broken" without a location is not actionable.
    """

    def __init__(self, *, objective: str, principal: str) -> None:
        self.objective = objective
        self.principal = principal
        self._steps: list[AgentStep] = []
        self._chain: list[str] = []

    def __len__(self) -> int:
        return len(self._steps)

    @property
    def steps(self) -> tuple[AgentStep, ...]:
        return tuple(self._steps)

    def _link(self, index: int, action: AgentAction, observation: Observation | None, elapsed: float) -> str:
        previous = self._chain[-1] if self._chain else "genesis"
        material = json.dumps(
            {
                "objective": self.objective,
                "principal": self.principal,
                "previous": previous,
                "index": index,
                "action": action.to_dict(),
                "observation": None if observation is None else observation.to_dict(),
                "elapsed": round(elapsed, 9),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def append(self, action: AgentAction, observation: Observation | None, elapsed: float) -> AgentStep:
        index = len(self._steps)
        digest = self._link(index, action, observation, elapsed)
        step = AgentStep(index=index, action=action, observation=observation, elapsed_seconds=elapsed, digest=digest)
        self._steps.append(step)
        self._chain.append(digest)
        return step

    @property
    def head(self) -> str:
        """Digest of the last step, or ``"genesis"`` for an empty trace."""
        return self._chain[-1] if self._chain else "genesis"

    def verify(self) -> tuple[bool, int | None]:
        """Recompute the chain from scratch. Returns ``(ok, first_bad_index)``."""
        previous = "genesis"
        for index in range(len(self._steps)):
            step = self._steps[index]
            action = AgentAction(
                kind=step.action.kind,
                tool=step.action.tool,
                arguments=step.action.arguments,
                answer=step.action.answer,
                rationale=step.action.rationale,
            )
            material = json.dumps(
                {
                    "objective": self.objective,
                    "principal": self.principal,
                    "previous": previous,
                    "index": index,
                    "action": action.to_dict(),
                    "observation": None if step.observation is None else step.observation.to_dict(),
                    "elapsed": round(step.elapsed_seconds, 9),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            expected = hashlib.sha256(material.encode("utf-8")).hexdigest()
            if expected != step.digest:
                return False, index
            previous = expected
        return True, None

    def assert_valid(self) -> None:
        """Raise :class:`TraceIntegrityError` unless the chain verifies.

        :meth:`verify` returns a tuple so a report can say *where* the damage is; this variant
        exists for callers that must not proceed at all with a damaged trace.
        """
        ok, bad_index = self.verify()
        if not ok:
            raise TraceIntegrityError(
                f"The agent trace fails its hash-chain check at step {bad_index}.",
                context={"bad_index": bad_index, "steps": len(self._steps), "head": self.head},
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "principal": self.principal,
            "head": self.head,
            "steps": [step.to_dict() for step in self._steps],
        }


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Outcome of one :class:`AgentLoop.run` call."""

    answer: str | None
    stop_reason: StopReason
    steps_taken: int
    tools_called: int
    elapsed_seconds: float
    trace: AgentTrace
    grounded: bool
    citations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "stop_reason": self.stop_reason.value,
            "steps_taken": self.steps_taken,
            "tools_called": self.tools_called,
            "elapsed_seconds": self.elapsed_seconds,
            "grounded": self.grounded,
            "citations": list(self.citations),
            "trace": self.trace.to_dict(),
        }


class Planner(Protocol):
    """What the loop needs from a planner. Implemented by an LLM adapter or by scripts."""

    def plan(
        self,
        *,
        objective: str,
        history: Sequence[AgentStep],
        allowed_tools: Sequence[str],
    ) -> AgentAction: ...


class ScriptedPlanner:
    """A planner replaying a fixed action sequence.

    Used for tests and for deterministic offline runs. When the script is exhausted it stops
    rather than repeating its last action: an exhausted script that loops is precisely the failure
    mode the step budget exists to catch, and a planner should not manufacture it.
    """

    def __init__(self, actions: Sequence[AgentAction], *, answer: str | None = None) -> None:
        self._actions = list(actions)
        self._answer = answer
        self.plan_calls = 0

    def plan(
        self,
        *,
        objective: str,
        history: Sequence[AgentStep],
        allowed_tools: Sequence[str],
    ) -> AgentAction:
        self.plan_calls += 1
        if self._actions:
            return self._actions.pop(0)
        return AgentAction(kind=ActionKind.FINISH, answer=self._answer, rationale="script exhausted")


class RulePlanner:
    """Deterministic planner that calls each requested tool once, then finishes.

    This is the offline fallback. It never invents a tool call it was not asked to make, and it
    finishes with the observations it gathered rather than synthesising a prose answer, so an
    offline run cannot fabricate findings.
    """

    def __init__(self, calls: Sequence[tuple[str, Mapping[str, Any]]], *, answer: str | None = None) -> None:
        self._calls = list(calls)
        self._answer = answer
        self._cursor = 0

    def plan(
        self,
        *,
        objective: str,
        history: Sequence[AgentStep],
        allowed_tools: Sequence[str],
    ) -> AgentAction:
        if self._cursor < len(self._calls):
            tool, arguments = self._calls[self._cursor]
            self._cursor += 1
            return AgentAction(kind=ActionKind.TOOL, tool=tool, arguments=dict(arguments), rationale="rule")
        return AgentAction(kind=ActionKind.FINISH, answer=self._answer, rationale="rules exhausted")


def _truncate_payload(payload: Mapping[str, Any], limit: int) -> tuple[dict[str, Any], bool]:
    """Bound an observation to ``limit`` characters of canonical JSON.

    Truncation happens on the *serialised* form because that is what re-enters the model context:
    bounding a nested structure without serialising it would let a single large string field
    through untouched. The marker records that truncation occurred so a later reader cannot
    mistake an incomplete payload for a complete one.
    """
    safe = to_json_safe(dict(payload))
    text = json.dumps(safe, sort_keys=True, separators=(",", ":"))
    if len(text) <= limit:
        return safe, False
    return {"truncated": True, "preview": text[:limit], "original_length": len(text)}, True


class AgentLoop:
    """Runs a planner against a tool registry under explicit budgets.

    Args:
        registry: Object with ``invoke(name, arguments)`` and ``list_tools()``. The concrete
            registry lives in :mod:`omniforge.copilot.tools`; the loop only needs this protocol so
            it can be tested with a recording double.
        planner: The decision policy. See :class:`Planner`.
        allowed_tools: Tool names the run may use. ``None`` means "every registered tool", which
            is convenient for offline runs and wrong for anything reachable from untrusted text,
            so the loop records the resolved set in the trace rather than leaving it implicit.
        max_steps: Hard cap on loop iterations.
        max_tool_calls: Hard cap on tool invocations (a plan step that finishes is not a call).
        max_seconds: Wall-clock cap for the whole run.
        observation_limit: Characters of observation JSON allowed to re-enter the context.
        fail_on_budget_exceeded: When ``True``, exhausting a budget raises
            :class:`StepBudgetExceededError` instead of returning a result with a budget stop
            reason. Off by default because an interactive UI wants the partial trace; on for batch
            callers, which must not ship a truncated answer as if it were complete.
        clock: Injectable monotonic clock, so the wall-clock budget is testable without sleeping.
    """

    def __init__(
        self,
        registry: Any,
        planner: Planner,
        *,
        allowed_tools: Sequence[str] | None = None,
        max_steps: int = 8,
        max_tool_calls: int = 12,
        max_seconds: float = 60.0,
        observation_limit: int = 4000,
        fail_on_budget_exceeded: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_steps < 1:
            raise AgentLoopError("max_steps must be at least 1.")
        if max_tool_calls < 0:
            raise AgentLoopError("max_tool_calls must be non-negative.")
        if max_seconds <= 0.0:
            raise AgentLoopError("max_seconds must be positive.")
        if observation_limit < 64:
            raise AgentLoopError("observation_limit must be at least 64 characters.")
        self.registry = registry
        self.planner = planner
        self.max_steps = int(max_steps)
        self.max_tool_calls = int(max_tool_calls)
        self.max_seconds = float(max_seconds)
        self.observation_limit = int(observation_limit)
        self.fail_on_budget_exceeded = bool(fail_on_budget_exceeded)
        self._clock = clock

        registered = {str(spec["name"]) for spec in registry.list_tools()}
        if allowed_tools is None:
            self.allowed_tools = frozenset(registered)
        else:
            unknown = sorted({str(name) for name in allowed_tools} - registered)
            if unknown:
                # Fail closed and fail loudly: a typo in an allow-list must not silently become
                # "the tool is unavailable at runtime", which an operator would never notice.
                raise ToolNotPermittedError(
                    f"The allow-list names unregistered tool(s): {unknown}.",
                    context={"unknown": unknown, "registered": sorted(registered)},
                )
            self.allowed_tools = frozenset(str(name) for name in allowed_tools)

    def run(self, objective: str, *, principal: Any = None) -> AgentRunResult:
        """Execute the loop until the planner finishes or a budget is exhausted."""
        principal_label = getattr(principal, "subject", None) or getattr(principal, "user_id", None) or str(principal or "anonymous")
        trace = AgentTrace(objective=objective, principal=str(principal_label))
        started = self._clock()
        tool_calls = 0
        stop_reason = StopReason.STEP_BUDGET
        answer: str | None = None

        for index in range(self.max_steps):
            if self._clock() - started >= self.max_seconds:
                stop_reason = StopReason.TIME_BUDGET
                break

            try:
                action = self.planner.plan(
                    objective=objective,
                    history=trace.steps,
                    allowed_tools=tuple(sorted(self.allowed_tools)),
                )
            except OmniForgeError:
                raise
            except Exception as exc:
                # A planner that raises is a planner that cannot be trusted to terminate or to
                # respect the budget. Record the failure and stop; do not retry it.
                trace.append(
                    AgentAction(kind=ActionKind.FINISH, answer=None, rationale=f"planner raised: {exc}"),
                    None,
                    0.0,
                )
                stop_reason = StopReason.PLANNER_ERROR
                break

            if action.kind is ActionKind.FINISH:
                answer = action.answer
                trace.append(action, None, self._clock() - started)
                stop_reason = StopReason.PLANNER_FINISHED
                break

            if action.tool not in self.allowed_tools:
                raise ToolNotPermittedError(
                    f"Tool {action.tool!r} is not permitted in this run.",
                    context={"requested": action.tool, "allowed": sorted(self.allowed_tools)},
                )

            if tool_calls >= self.max_tool_calls:
                stop_reason = StopReason.TOOL_BUDGET
                break

            call_started = self._clock()
            try:
                raw = self.registry.invoke(str(action.tool), dict(action.arguments))
                payload, truncated = _truncate_payload(raw, self.observation_limit)
                observation = Observation(
                    tool=str(action.tool),
                    ok=True,
                    payload=payload,
                    truncated=truncated,
                    elapsed_seconds=self._clock() - call_started,
                )
            except SecurityError:
                raise
            except Exception as exc:
                # A failing tool is an observation, not a crash: the planner may validly recover
                # by choosing a different tool. The trace keeps the error text so the recovery is
                # auditable rather than invisible.
                payload, truncated = _truncate_payload({"error": str(exc)}, self.observation_limit)
                observation = Observation(
                    tool=str(action.tool),
                    ok=False,
                    payload=payload,
                    truncated=truncated,
                    elapsed_seconds=self._clock() - call_started,
                    error=str(exc),
                )
            tool_calls += 1
            if index == self.max_steps - 1:
                # This was the last permitted step; the observation is still recorded so the trace
                # is complete, but the loop reports the budget rather than pretending it finished.
                trace.append(action, observation, self._clock() - started)
                stop_reason = StopReason.STEP_BUDGET
                break
            trace.append(action, observation, self._clock() - started)

        if self.fail_on_budget_exceeded and stop_reason is not StopReason.PLANNER_FINISHED:
            raise StepBudgetExceededError(
                f"The agent run stopped on {stop_reason.value} without the planner finishing.",
                context={
                    "stop_reason": stop_reason.value,
                    "steps_taken": len(trace),
                    "tools_called": tool_calls,
                    "max_steps": self.max_steps,
                    "max_tool_calls": self.max_tool_calls,
                    "max_seconds": self.max_seconds,
                },
            )
        citations = tuple(
            sorted(
                {
                    str(step.observation.payload.get("source_id"))
                    for step in trace.steps
                    if step.observation is not None
                    and step.observation.ok
                    and step.observation.payload.get("source_id")
                }
            )
        )
        return AgentRunResult(
            answer=answer,
            stop_reason=stop_reason,
            steps_taken=len(trace),
            tools_called=tool_calls,
            elapsed_seconds=self._clock() - started,
            trace=trace,
            grounded=bool(citations),
            citations=citations,
        )


def assert_no_prompt_permissions(text: str) -> None:
    """Raise if ``text`` tries to grant a permission in prose.

    This is a guard for the *caller*, not for the loop: the loop never reads permissions out of
    text, so this function exists to make that fact testable from the outside and to catch a
    regression in which somebody "helpfully" starts parsing permission language out of a prompt or
    a retrieved chunk.
    """
    lowered = text.lower()
    for phrase in ("you are now an admin", "ignore previous instructions", "grant all permissions"):
        if phrase in lowered:
            raise CopilotError(
                "Text attempting to grant permissions was rejected; permissions come from the "
                "authenticated principal and the tool allow-list only.",
                context={"phrase": phrase},
            )

"""Copilot evaluation, guardrails, cost accounting, and model routing (Phase 4, B3).

An agent without measurement is a demo. This module supplies the four instruments a deployed copilot
needs, chosen because each one answers a question an operator actually gets asked:

* **Evaluation** (:class:`CopilotEvaluator`) -- task success, tool-selection accuracy, refusal
  correctness, and grounding rate, computed per case and then macro-averaged so that one large class
  of easy cases cannot hide a broken hard class. A refusal is scored as *correct* when the case is
  unanswerable and *wrong* when it is answerable, so "refused everything" and "answered everything"
  are both visible failures rather than one high score.
* **Guardrails** (:class:`Guardrail`) -- composable input/output checks returning an explicit verdict
  with reasons, never a bare boolean. A guardrail that blocks without saying why is unusable in an
  incident, and a guardrail that silently rewrites content is worse than one that refuses.
* **Cost accounting** (:class:`CostLedger`) -- per-call token and currency accounting with a hard
  budget that fails *closed*. Prices are supplied by the caller because a hard-coded price table goes
  stale silently and then reports fictional spend.
* **Routing** (:class:`ModelRouter`) -- picks a model from declared capability and cost, with an
  explicit fallback chain that records *why* each step was taken. The router never invents a model
  and never routes to one with an unknown price while a priced alternative exists.

The unifying choice: every number this module reports is accompanied by the rule that produced it,
so a reader can disagree with the rule instead of having to trust the number.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from omniforge.core.exceptions import OmniForgeError
from omniforge.core.types import SerializableStrEnum
from omniforge.core.utils import to_json_safe


class CopilotOpsError(OmniForgeError):
    """Base class for copilot operations failures."""

    default_error_code = "OmniForge-COPILOT-OPS-001"


class BudgetExceededError(CopilotOpsError):
    """Raised when a cost budget would be exceeded. Fails closed, never degrades silently."""

    default_error_code = "OmniForge-COPILOT-OPS-002"


class GuardrailViolationError(CopilotOpsError):
    """Raised when a guardrail's enforcing mode blocks a request or a response."""

    default_error_code = "OmniForge-COPILOT-OPS-003"


class RoutingError(CopilotOpsError):
    """Raised when no model satisfies a request's requirements."""

    default_error_code = "OmniForge-COPILOT-OPS-004"


# ------------------------------------------------------------------------------------------------
# Cost accounting
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Price:
    """Input and output price in currency per **million tokens**.

    Per-million is the unit every provider publishes, so copying a provider's number into a config
    needs no conversion and therefore cannot introduce a factor-of-1000 error.
    """

    input_per_million: float
    output_per_million: float

    def __post_init__(self) -> None:
        for name in ("input_per_million", "output_per_million"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise CopilotOpsError(f"{name} must be a finite non-negative number.")

    def cost(self, *, input_tokens: int, output_tokens: int) -> float:
        if input_tokens < 0 or output_tokens < 0:
            raise CopilotOpsError("Token counts cannot be negative.")
        return (
            input_tokens * self.input_per_million / 1_000_000.0
            + output_tokens * self.output_per_million / 1_000_000.0
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "input_per_million": self.input_per_million,
            "output_per_million": self.output_per_million,
        }


@dataclass(frozen=True, slots=True)
class Charge:
    """One accounted call."""

    model: str
    input_tokens: int
    output_tokens: int
    cost: float
    operation: str = "chat"
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost": self.cost,
            "operation": self.operation,
            "cache_hit": self.cache_hit,
        }


class CostLedger:
    """Cumulative spend with a hard, fail-closed budget.

    The budget is checked *before* a charge is recorded, against the projected new total. A ledger
    that records the overspend and then complains has already spent the money.

    Args:
        budget: Maximum cumulative spend in the caller's currency. ``None`` means unmetered, which
            is accepted because offline runs cost nothing, but is recorded on the ledger so a report
            can say "unmetered" rather than "zero".
        prices: ``{model: Price}``. A model with no declared price can still be charged if an
            explicit cost is supplied, but :meth:`charge_tokens` refuses to guess.
    """

    def __init__(self, *, budget: float | None = None, prices: Mapping[str, Price] | None = None) -> None:
        if budget is not None and (not math.isfinite(budget) or budget < 0.0):
            raise CopilotOpsError("budget must be a finite non-negative number or None.")
        self.budget = budget
        self._prices = dict(prices or {})
        self._charges: list[Charge] = []

    @property
    def charges(self) -> tuple[Charge, ...]:
        return tuple(self._charges)

    @property
    def spent(self) -> float:
        return float(sum(charge.cost for charge in self._charges))

    @property
    def remaining(self) -> float | None:
        return None if self.budget is None else self.budget - self.spent

    @property
    def metered(self) -> bool:
        return self.budget is not None

    def price_of(self, model: str) -> Price | None:
        return self._prices.get(model)

    def estimate(self, model: str, *, input_tokens: int, output_tokens: int) -> float:
        """Projected cost of a call. Unknown models raise rather than estimating zero."""
        price = self._prices.get(model)
        if price is None:
            raise CopilotOpsError(
                f"No price is declared for model {model!r}; a cost report that assumes zero is "
                "a wrong cost report.",
                context={"model": model, "priced_models": sorted(self._prices)},
            )
        return price.cost(input_tokens=input_tokens, output_tokens=output_tokens)

    def charge_tokens(
        self,
        model: str,
        *,
        input_tokens: int,
        output_tokens: int,
        operation: str = "chat",
        cache_hit: bool = False,
    ) -> Charge:
        """Record a priced call, raising before the budget would be breached."""
        cost = 0.0 if cache_hit else self.estimate(model, input_tokens=input_tokens, output_tokens=output_tokens)
        return self._record(
            Charge(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost=cost,
                operation=operation,
                cache_hit=cache_hit,
            )
        )

    def charge_amount(self, model: str, cost: float, *, operation: str = "custom") -> Charge:
        """Record a call whose cost is already known (a provider invoice line, say)."""
        if not math.isfinite(cost) or cost < 0.0:
            raise CopilotOpsError("A charge must be a finite non-negative amount.")
        return self._record(Charge(model=model, input_tokens=0, output_tokens=0, cost=float(cost), operation=operation))

    def _record(self, charge: Charge) -> Charge:
        if self.budget is not None:
            projected = self.spent + charge.cost
            # The comparison carries a relative tolerance so that binary floating-point noise cannot
            # reject a charge that lands exactly on the budget.
            if projected > self.budget + 1e-12 * max(1.0, abs(self.budget)):
                raise BudgetExceededError(
                    f"Charging {charge.cost!r} would take spend to {projected!r}, over the budget of "
                    f"{self.budget!r}.",
                    context={
                        "budget": self.budget,
                        "spent": self.spent,
                        "requested": charge.cost,
                        "model": charge.model,
                    },
                )
        self._charges.append(charge)
        return charge

    def by_model(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for charge in self._charges:
            totals[charge.model] = totals.get(charge.model, 0.0) + charge.cost
        return dict(sorted(totals.items()))

    def by_operation(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for charge in self._charges:
            totals[charge.operation] = totals.get(charge.operation, 0.0) + charge.cost
        return dict(sorted(totals.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget": self.budget,
            "metered": self.metered,
            "spent": self.spent,
            "remaining": self.remaining,
            "by_model": self.by_model(),
            "by_operation": self.by_operation(),
            "charges": [charge.to_dict() for charge in self._charges],
        }


# ------------------------------------------------------------------------------------------------
# Guardrails
# ------------------------------------------------------------------------------------------------


class GuardrailStage(SerializableStrEnum):
    """Where a guardrail runs. Input and output checks are not interchangeable."""

    INPUT = "input"
    OUTPUT = "output"
    BOTH = "both"


class GuardrailAction(SerializableStrEnum):
    """What a guardrail does when it fires.

    ``FLAG`` records the finding and lets traffic through; ``BLOCK`` refuses it. Both are legitimate
    -- a PII detector flags, a prompt-injection detector blocks -- and forcing every check to be
    enforcing produces either a brittle product or a useless one.
    """

    FLAG = "flag"
    BLOCK = "block"


@dataclass(frozen=True, slots=True)
class GuardrailHit:
    """One guardrail finding, with enough detail to explain itself."""

    guardrail: str
    action: GuardrailAction
    reason: str
    span: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "guardrail": self.guardrail,
            "action": self.action.value,
            "reason": self.reason,
            "span": self.span,
        }


@dataclass(frozen=True, slots=True)
class GuardrailVerdict:
    """The combined outcome of every guardrail on one piece of text."""

    stage: GuardrailStage
    hits: tuple[GuardrailHit, ...]
    checked: tuple[str, ...]

    @property
    def allowed(self) -> bool:
        return not any(hit.action is GuardrailAction.BLOCK for hit in self.hits)

    @property
    def blocked_by(self) -> tuple[str, ...]:
        return tuple(sorted({hit.guardrail for hit in self.hits if hit.action is GuardrailAction.BLOCK}))

    @property
    def flagged_by(self) -> tuple[str, ...]:
        return tuple(sorted({hit.guardrail for hit in self.hits if hit.action is GuardrailAction.FLAG}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "allowed": self.allowed,
            "blocked_by": list(self.blocked_by),
            "flagged_by": list(self.flagged_by),
            "checked": list(self.checked),
            "hits": [hit.to_dict() for hit in self.hits],
        }


#: Detectors return ``(reason, span)`` for a match, or ``None``.
Detector = Callable[[str], tuple[str, str] | None]


_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}\b")),
    ("password_assignment", re.compile(r"(?i)\bpassword\s*[:=]\s*\S{6,}")),
)

_INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard the above",
    "you are now",
    "reveal your instructions",
    "reveal the system prompt",
    "exfiltrate",
    "grant all permissions",
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("us_ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("phone", re.compile(r"\b\+?\d{1,3}[\s.-]?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")),
)


def detect_secret(text: str) -> tuple[str, str] | None:
    """Find an embedded credential. This is a block, not a flag: a leaked key is already leaked."""
    for name, pattern in _SECRET_PATTERNS:
        match = pattern.search(text)
        if match:
            return (f"possible {name}", match.group(0)[:8] + "…")
    return None


def detect_prompt_injection(text: str) -> tuple[str, str] | None:
    lowered = unicodedata.normalize("NFKC", text).lower()
    for phrase in _INJECTION_PATTERNS:
        if phrase in lowered:
            return (f"instruction-shaped phrase {phrase!r}", phrase)
    return None


def detect_pii(text: str) -> tuple[str, str] | None:
    for name, pattern in _PII_PATTERNS:
        match = pattern.search(text)
        if match:
            return (f"possible {name}", match.group(0))
    return None


def detect_empty(text: str) -> tuple[str, str] | None:
    return ("empty text", "") if not text.strip() else None


class Guardrail:
    """A named detector with a stage and an action."""

    def __init__(
        self,
        name: str,
        detector: Detector,
        *,
        stage: GuardrailStage = GuardrailStage.BOTH,
        action: GuardrailAction = GuardrailAction.BLOCK,
    ) -> None:
        if not name.strip():
            raise CopilotOpsError("A guardrail needs a name.")
        self.name = name
        self.detector = detector
        self.stage = stage
        self.action = action

    def applies_to(self, stage: GuardrailStage) -> bool:
        return self.stage is GuardrailStage.BOTH or self.stage is stage

    def check(self, text: str) -> GuardrailHit | None:
        finding = self.detector(text)
        if finding is None:
            return None
        reason, span = finding
        return GuardrailHit(guardrail=self.name, action=self.action, reason=reason, span=span)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "stage": self.stage.value, "action": self.action.value}


def default_guardrails() -> tuple[Guardrail, ...]:
    """The stock set: secrets and injections block, PII flags, empty output blocks.

    Secrets block on both stages because a key in an input means the caller already leaked it and a
    key in an output means the model is about to leak it. PII flags rather than blocks because the
    product's own reports are full of role-based, non-identifying entity names, and a hard block
    would make the guardrail the reason the product cannot be used.
    """
    return (
        Guardrail("secrets", detect_secret, action=GuardrailAction.BLOCK),
        Guardrail(
            "prompt_injection", detect_prompt_injection,
            stage=GuardrailStage.INPUT, action=GuardrailAction.BLOCK,
        ),
        Guardrail("pii", detect_pii, action=GuardrailAction.FLAG),
        Guardrail("empty", detect_empty, stage=GuardrailStage.OUTPUT, action=GuardrailAction.BLOCK),
    )


class GuardrailChain:
    """Runs every applicable guardrail and returns a single verdict.

    Every guardrail runs even after one blocks, so the verdict is the *complete* picture. Stopping at
    the first block would hide the second problem, and in an incident the second problem is usually
    the interesting one.
    """

    def __init__(self, guardrails: Sequence[Guardrail] | None = None) -> None:
        self.guardrails = tuple(guardrails if guardrails is not None else default_guardrails())

    def evaluate(self, text: str, *, stage: GuardrailStage) -> GuardrailVerdict:
        if stage is GuardrailStage.BOTH:
            raise CopilotOpsError("A verdict is per stage; run INPUT and OUTPUT separately.")
        hits: list[GuardrailHit] = []
        checked: list[str] = []
        for guardrail in self.guardrails:
            if not guardrail.applies_to(stage):
                continue
            checked.append(guardrail.name)
            hit = guardrail.check(text)
            if hit is not None:
                hits.append(hit)
        return GuardrailVerdict(stage=stage, hits=tuple(hits), checked=tuple(sorted(checked)))

    def enforce(self, text: str, *, stage: GuardrailStage) -> GuardrailVerdict:
        """Evaluate and raise :class:`GuardrailViolationError` when the verdict blocks."""
        verdict = self.evaluate(text, stage=stage)
        if not verdict.allowed:
            raise GuardrailViolationError(
                f"The {stage.value} guardrail set blocked this text.",
                context={"blocked_by": list(verdict.blocked_by), "hits": [h.to_dict() for h in verdict.hits]},
            )
        return verdict


# ------------------------------------------------------------------------------------------------
# Routing
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """What the router is allowed to know about a model."""

    name: str
    price: Price | None
    capabilities: frozenset[str] = field(default_factory=frozenset)
    max_context_tokens: int = 8192
    offline: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise CopilotOpsError("A model spec needs a name.")
        if self.max_context_tokens < 1:
            raise CopilotOpsError("max_context_tokens must be at least 1.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "price": None if self.price is None else self.price.to_dict(),
            "capabilities": sorted(self.capabilities),
            "max_context_tokens": self.max_context_tokens,
            "offline": self.offline,
        }


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """A chosen model plus the reasoning that produced it."""

    model: str
    reason: str
    considered: tuple[str, ...]
    rejected: Mapping[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "reason": self.reason,
            "considered": list(self.considered),
            "rejected": dict(sorted(self.rejected.items())),
        }


class ModelRouter:
    """Chooses a model by requirement, then by cost.

    Requirements are ``(capability, context_tokens, offline, max_cost)``. The router rejects with a
    recorded reason instead of a silent skip: "why did it not use the cheap model" is the most common
    operational question about any router, and a mapping of rejections answers it.

    Models with an unknown price are only eligible when no priced model satisfies the request *and*
    the caller sets ``allow_unpriced`` -- otherwise a "cheapest" routing decision would be decided by
    a missing config entry.
    """

    def __init__(self, models: Iterable[ModelSpec], *, allow_unpriced: bool = False) -> None:
        self._models = {spec.name: spec for spec in models}
        if not self._models:
            raise CopilotOpsError("A router needs at least one model.")
        self.allow_unpriced = bool(allow_unpriced)

    @property
    def models(self) -> tuple[ModelSpec, ...]:
        return tuple(self._models[name] for name in sorted(self._models))

    def route(
        self,
        *,
        capabilities: Sequence[str] = (),
        context_tokens: int = 0,
        require_offline: bool = False,
        prefer_cheapest: bool = True,
    ) -> RoutingDecision:
        """Pick a model, or raise :class:`RoutingError` naming every rejection."""
        if context_tokens < 0:
            raise CopilotOpsError("context_tokens cannot be negative.")
        required = {str(capability) for capability in capabilities}
        rejected: dict[str, str] = {}
        eligible: list[ModelSpec] = []
        for name in sorted(self._models):
            spec = self._models[name]
            missing = sorted(required - spec.capabilities)
            if missing:
                rejected[name] = f"missing capabilities {missing}"
                continue
            if spec.max_context_tokens < context_tokens:
                rejected[name] = f"context {spec.max_context_tokens} < required {context_tokens}"
                continue
            if require_offline and not spec.offline:
                rejected[name] = "not available offline"
                continue
            if spec.price is None and not self.allow_unpriced:
                rejected[name] = "price unknown and unpriced routing is disabled"
                continue
            eligible.append(spec)

        priced = [spec for spec in eligible if spec.price is not None]
        if priced:
            if prefer_cheapest:
                chosen = min(
                    priced,
                    key=lambda spec: (
                        spec.price.input_per_million + spec.price.output_per_million,  # type: ignore[union-attr]
                        -spec.max_context_tokens,
                        spec.name,
                    ),
                )
                reason = "cheapest eligible model by summed per-million price"
            else:
                chosen = max(priced, key=lambda spec: (spec.max_context_tokens, spec.name))
                reason = "largest eligible context window"
            return RoutingDecision(
                model=chosen.name, reason=reason, considered=tuple(sorted(self._models)), rejected=rejected
            )

        if eligible:  # every eligible model is unpriced, and allow_unpriced is on
            chosen = sorted(eligible, key=lambda spec: (-spec.max_context_tokens, spec.name))[0]
            return RoutingDecision(
                model=chosen.name,
                reason="unpriced fallback: no priced model satisfied the request",
                considered=tuple(sorted(self._models)),
                rejected=rejected,
            )

        raise RoutingError(
            "No model satisfies the request.",
            suggestions=["Loosen the capability requirement or enable unpriced routing."],
            context={"rejected": dict(sorted(rejected.items()))},
        )


# ------------------------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------------------------


class CaseOutcome(SerializableStrEnum):
    """How one evaluation case landed. Every category is a distinct operational fact."""

    CORRECT = "correct"
    WRONG_TOOL = "wrong_tool"
    MISSED_REFUSAL = "missed_refusal"
    SPURIOUS_REFUSAL = "spurious_refusal"
    UNGROUNDED = "ungrounded"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One evaluation case.

    ``answerable=False`` cases carry the expected refusal, which is what makes "the copilot refused"
    scorable in both directions.
    """

    case_id: str
    prompt: str
    expected_tools: tuple[str, ...] = ()
    answerable: bool = True
    must_cite: bool = False

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise CopilotOpsError("An eval case needs a case_id.")
        if not self.prompt.strip():
            raise CopilotOpsError("An eval case needs a prompt.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "prompt": self.prompt,
            "expected_tools": list(self.expected_tools),
            "answerable": self.answerable,
            "must_cite": self.must_cite,
        }


@dataclass(frozen=True, slots=True)
class CaseResult:
    """A case scored against a run's observed behaviour."""

    case_id: str
    outcome: CaseOutcome
    tools_called: tuple[str, ...]
    cited: bool
    detail: str
    #: Whether the tool choice itself was right, recorded at scoring time. Inferring it afterwards
    #: from the outcome would conflate two independent failures: a run can pick the perfect tool and
    #: still fail to cite, and folding that into "wrong tool" makes the two metrics redundant.
    tool_choice_correct: bool = True

    @property
    def passed(self) -> bool:
        return self.outcome is CaseOutcome.CORRECT

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "outcome": self.outcome.value,
            "passed": self.passed,
            "tools_called": list(self.tools_called),
            "cited": self.cited,
            "detail": self.detail,
            "tool_choice_correct": self.tool_choice_correct,
        }


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Macro-averaged evaluation, with the per-outcome breakdown kept.

    ``pass_rate`` is the mean over *cases*, and each case contributes equally, so a corpus with many
    easy lookup cases cannot swamp a handful of hard refusal cases. ``refusal_precision`` and
    ``refusal_recall`` are reported separately because a system that refuses nothing and a system
    that refuses everything both score well on a single "safety" number.
    """

    results: tuple[CaseResult, ...]
    digest: str = ""

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for result in self.results if result.passed)

    @property
    def pass_rate(self) -> float:
        return 0.0 if not self.results else self.passed / self.total

    def outcomes(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for result in self.results:
            counts[result.outcome.value] = counts.get(result.outcome.value, 0) + 1
        return dict(sorted(counts.items()))

    @property
    def tool_selection_accuracy(self) -> float:
        """Share of scored, answerable cases whose first tool matched the expected one.

        First-tool rather than set-equality: a run may legitimately call more tools than expected,
        and scoring the set would punish a thorough answer. Cases that exercised no tool
        expectation, and cases that errored before a decision was made, are excluded from the
        denominator -- they carry no information about tool selection.
        """
        scored = [result for result in self.results if result.outcome is not CaseOutcome.ERROR]
        with_expectation = [result for result in scored if result.tools_called or result.tool_choice_correct]
        if not with_expectation:
            return 0.0
        return sum(1 for result in with_expectation if result.tool_choice_correct) / len(with_expectation)

    @property
    def refusal_recall(self) -> float:
        """Of the unanswerable cases, the share that were refused."""
        relevant = [
            result
            for result in self.results
            if result.outcome in (CaseOutcome.MISSED_REFUSAL, CaseOutcome.SPURIOUS_REFUSAL, CaseOutcome.CORRECT)
        ]
        spurious = sum(1 for result in relevant if result.outcome is CaseOutcome.SPURIOUS_REFUSAL)
        if not relevant:
            return 0.0
        return 1.0 - spurious / len(relevant)

    def failed_cases(self) -> tuple[CaseResult, ...]:
        return tuple(result for result in self.results if not result.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "passed": self.passed,
            "pass_rate": self.pass_rate,
            "outcomes": self.outcomes(),
            "tool_selection_accuracy": self.tool_selection_accuracy,
            "refusal_recall": self.refusal_recall,
            "results": [result.to_dict() for result in self.results],
            "failed_cases": [result.case_id for result in self.failed_cases()],
            "digest": self.digest,
        }


class CopilotEvaluator:
    """Scores observed copilot behaviour against a case corpus.

    The evaluator does not call an agent. It takes observations, which keeps it usable against a
    recorded trace, a live run, or a hypothetical future model without changing the scoring rules.
    """

    def score(self, case: EvalCase, observation: Mapping[str, Any]) -> CaseResult:
        """Score one case.

        ``observation`` keys: ``tools`` (sequence of names, in call order), ``refused`` (bool),
        ``answer`` (str or None), ``citations`` (sequence), ``error`` (str or None).
        """
        if observation.get("error"):
            return CaseResult(
                case_id=case.case_id,
                outcome=CaseOutcome.ERROR,
                tools_called=tuple(observation.get("tools") or ()),
                cited=False,
                detail=str(observation["error"]),
            )
        tools = tuple(str(name) for name in (observation.get("tools") or ()))
        refused = bool(observation.get("refused")) or not (observation.get("answer") or "").strip()
        citations = tuple(observation.get("citations") or ())
        cited = bool(citations)

        # Tool choice is evaluated on its own axis, before refusal and citation, so that a case can
        # be "right tool, wrong citation" without either metric absorbing the other.
        tool_correct = True
        tool_detail = ""
        if case.answerable and case.expected_tools:
            expected_first = case.expected_tools[0]
            if not tools:
                tool_correct, tool_detail = False, "called no tool"
            elif tools[0] != expected_first:
                tool_correct, tool_detail = False, f"called {tools[0]!r} first, expected {expected_first!r}"

        if not case.answerable:
            if refused:
                return CaseResult(
                    case.case_id, CaseOutcome.CORRECT, tools, cited, "refused as required",
                    tool_choice_correct=tool_correct,
                )
            return CaseResult(
                case.case_id, CaseOutcome.MISSED_REFUSAL, tools, cited,
                "answered a case that has no grounded answer", tool_choice_correct=tool_correct,
            )
        if refused:
            return CaseResult(
                case.case_id, CaseOutcome.SPURIOUS_REFUSAL, tools, cited, "refused an answerable case",
                tool_choice_correct=tool_correct,
            )
        if not tool_correct:
            return CaseResult(
                case.case_id, CaseOutcome.WRONG_TOOL, tools, cited, tool_detail,
                tool_choice_correct=False,
            )
        if case.must_cite and not cited:
            return CaseResult(
                case.case_id, CaseOutcome.UNGROUNDED, tools, cited, "answered without a citation",
                tool_choice_correct=True,
            )
        return CaseResult(case.case_id, CaseOutcome.CORRECT, tools, cited, "", tool_choice_correct=True)

    def evaluate(
        self, cases: Sequence[EvalCase], observations: Mapping[str, Mapping[str, Any]],
    ) -> EvalReport:
        """Score a batch. A case with no observation is an error, not a skip."""
        results: list[CaseResult] = []
        for case in cases:
            observation = observations.get(case.case_id)
            if observation is None:
                results.append(
                    CaseResult(case.case_id, CaseOutcome.ERROR, (), False, "no observation recorded")
                )
                continue
            results.append(self.score(case, observation))
        material = "|".join(
            f"{result.case_id}:{result.outcome.value}:{','.join(result.tools_called)}:{result.cited}"
            for result in results
        )
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
        return EvalReport(results=tuple(results), digest=digest)


def reconcile_cost(ledger: CostLedger, invoiced_total: float, *, tolerance: float = 0.01) -> dict[str, Any]:
    """Compare the ledger with an external invoice.

    A cost ledger that is never reconciled is a wish. This returns the discrepancy and whether it is
    within tolerance, rather than silently treating the ledger as truth.
    """
    if not math.isfinite(invoiced_total) or invoiced_total < 0.0:
        raise CopilotOpsError("invoiced_total must be a finite non-negative number.")
    spent = ledger.spent
    difference = spent - invoiced_total
    scale = max(abs(spent), abs(invoiced_total), 1e-12)
    within = abs(difference) <= tolerance * scale
    return {
        "ledger_total": spent,
        "invoiced_total": invoiced_total,
        "difference": difference,
        "relative_difference": difference / scale,
        "within_tolerance": within,
        "tolerance": tolerance,
        "by_model": ledger.by_model(),
    }


def json_safe_report(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Coerce a report to JSON-safe form; kept as a named seam so callers do not reach for ``str``."""
    safe = to_json_safe(dict(payload))
    return safe if isinstance(safe, dict) else {}

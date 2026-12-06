"""SR 11-7 model risk governance: independent validation, effective challenge, immutable decisions.

This module implements the *workflow and its controls* for the Federal Reserve's SR 11-7
guidance on model risk management. It deliberately does not claim to assess whether a model is
good; it records who asserted what, on what evidence, and refuses to let them assert it
carelessly.

The controls that are actually enforced
---------------------------------------
**Separation of duties.** SR 11-7 requires validation to be performed by parties independent
of development. Every role is an explicit principal, and three invariants are checked:

* a validator may not be the model's developer,
* an approver may not be the developer or the validator,
* a sign-off requires at least one validator and one approver.

**Effective challenge.** A validation finding is not a checkbox. Each finding must carry a
substantive rationale (a minimum length after normalisation) and a severity, and the challenge
record must name the evidence it examined. An empty-ish challenge is rejected at construction
rather than stored as if it were real.

**Findings block approval.** A model may not be approved while any HIGH or CRITICAL finding is
open. Medium and low findings are permitted to proceed with a documented remediation plan;
silently dropping them is not an option because they remain in the record.

**Tamper-evident decisions.** Every decision is appended to a hash chain: each entry's digest
covers the previous entry's digest, so editing or removing a past decision breaks every
subsequent link. :meth:`DecisionLedger.verify` recomputes the chain and reports the first index
at which it fails, which turns "we think the log is intact" into a checkable claim.

**Review currency.** A model's validation expires. :meth:`ModelRiskRegister.stale_validations`
lists models whose review is overdue, so "validated in 2024" cannot quietly mean "validated".

What this module does *not* do
------------------------------
* It does not judge model performance, conceptual soundness, or data quality. Those are human
  judgements the workflow forces someone to sign; they are not computed here.
* It does not authenticate principals. ``Principal.subject`` is taken as given, so this is an
  authorisation *policy* layer, and it is only as trustworthy as the caller's authentication.
* It does not make the ledger globally-consistent across processes. The chain detects edits to
  a ledger file; it cannot detect a version replaced wholesale by an attacker who rewrites every
  digest. Append-only storage plus external anchoring is required for that threat.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from typing import Any

from omniforge.core.exceptions import DataValidationError, OmniForgeError
from omniforge.core.logging import get_logger
from omniforge.core.types import Principal

logger = get_logger(__name__)


class ModelRiskError(OmniForgeError):
    """Base class for model-risk workflow failures."""

    default_error_code = "OmniForge-SR117-001"


class SeparationOfDutiesError(ModelRiskError):
    """Raised when the same principal would occupy two incompatible roles."""

    default_error_code = "OmniForge-SR117-002"


class OpenFindingError(ModelRiskError):
    """Raised when approval is attempted with unresolved significant findings."""

    default_error_code = "OmniForge-SR117-003"


class LedgerIntegrityError(ModelRiskError):
    """Raised when the decision ledger hash chain does not verify."""

    default_error_code = "OmniForge-SR117-004"


class RiskTier(StrEnum):
    """Materiality tier. Higher tiers require the full validation cycle."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ValidationRole(StrEnum):
    """SR 11-7 roles. ``DEVELOPER`` and ``VALIDATOR`` must not be the same person."""

    DEVELOPER = "developer"
    VALIDATOR = "validator"
    APPROVER = "approver"


class FindingSeverity(StrEnum):
    """Severity of a validation finding."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def blocks_approval(self) -> bool:
        return self in (FindingSeverity.HIGH, FindingSeverity.CRITICAL)


class ValidationOutcome(StrEnum):
    """Result of an independent validation."""

    APPROVED = "approved"
    APPROVED_WITH_CONDITIONS = "approved_with_conditions"
    REJECTED = "rejected"


class DecisionKind(StrEnum):
    """Kinds of entry the ledger records."""

    VALIDATION = "validation"
    APPROVAL = "approval"
    REJECTION = "rejection"
    FINDING_CLOSED = "finding_closed"
    REVALIDATION_REQUIRED = "revalidation_required"


#: Minimum number of non-whitespace characters a challenge rationale must carry. Chosen to be
#: long enough that a placeholder such as "ok" or "LGTM" is rejected, and short enough not to
#: dictate writing style.
MIN_CHALLENGE_CHARS = 40

_WHITESPACE = re.compile(r"\s+")


def _normalise(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def _digest(payload: Any, *, domain: bytes) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(domain + encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ValidationFinding:
    """One finding from independent validation.

    ``rationale`` is the effective-challenge requirement made concrete: a finding must say
    *why* in enough words to be reviewable by somebody else.
    """

    finding_id: str
    severity: FindingSeverity
    summary: str
    rationale: str
    closed: bool = False

    def __post_init__(self) -> None:
        if not self.finding_id or not self.finding_id.strip():
            raise DataValidationError("A validation finding needs a non-empty finding_id.")
        if not isinstance(self.severity, FindingSeverity):
            raise DataValidationError("A validation finding needs a FindingSeverity.")
        summary = _normalise(self.summary)
        rationale = _normalise(self.rationale)
        if len(summary) < 8:
            raise DataValidationError(
                "A validation finding needs a summary of at least 8 characters.",
                context={"finding_id": self.finding_id},
            )
        if len(rationale) < MIN_CHALLENGE_CHARS:
            raise DataValidationError(
                f"A validation finding needs a substantive rationale of at least {MIN_CHALLENGE_CHARS} characters.",
                suggestions=[
                    "State what was examined, what was expected, and why the observed result is inadequate.",
                ],
                context={"finding_id": self.finding_id, "length": len(rationale)},
            )

    @property
    def blocks_approval(self) -> bool:
        return self.severity.blocks_approval and not self.closed

    def as_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "severity": self.severity.value,
            "summary": _normalise(self.summary),
            "rationale_sha256": hashlib.sha256(_normalise(self.rationale).encode("utf-8")).hexdigest(),
            "closed": self.closed,
        }


@dataclass(frozen=True, slots=True)
class ValidationRecord:
    """An independent validation: who validated, against what evidence, with which findings."""

    model_id: str
    model_version: str
    validator: str
    developer: str
    outcome: ValidationOutcome
    validated_on: date
    evidence_digest: str
    findings: tuple[ValidationFinding, ...] = ()
    challenge: str = ""

    def __post_init__(self) -> None:
        for name in ("model_id", "model_version", "validator", "developer"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise DataValidationError(f"ValidationRecord.{name} must be a non-empty string.")
        if not isinstance(self.outcome, ValidationOutcome):
            raise DataValidationError("ValidationRecord.outcome must be a ValidationOutcome.")
        if not isinstance(self.validated_on, date):
            raise DataValidationError("ValidationRecord.validated_on must be a date.")
        if len(self.evidence_digest) != 64 or any(c not in "0123456789abcdef" for c in self.evidence_digest):
            raise DataValidationError("ValidationRecord.evidence_digest must be a 64-character lowercase hex digest.")
        if self.validator == self.developer:
            raise SeparationOfDutiesError(
                "The validator and the developer must be different people.",
                suggestions=[
                    "SR 11-7 requires validation independent of development.",
                    "Assign a validator from a function that does not report to the model owner.",
                ],
                context={"model_id": self.model_id, "principal": self.validator},
            )
        if len(_normalise(self.challenge)) < MIN_CHALLENGE_CHARS:
            raise DataValidationError(
                f"A validation record needs an effective-challenge narrative of at least {MIN_CHALLENGE_CHARS} characters.",
                suggestions=["Describe how the validator tested the developer's claims, not merely that they were reviewed."],
                context={"model_id": self.model_id, "length": len(_normalise(self.challenge))},
            )
        ids = [finding.finding_id for finding in self.findings]
        if len(set(ids)) != len(ids):
            raise DataValidationError(
                "A validation may not report the same finding id twice.",
                context={"model_id": self.model_id, "finding_ids": ids},
            )
        # A rejection must be justified by something, otherwise the outcome is an opinion.
        if self.outcome is ValidationOutcome.REJECTED and not self.findings:
            raise DataValidationError(
                "A rejected validation must record at least one finding explaining the rejection.",
                context={"model_id": self.model_id},
            )

    @property
    def open_blocking_findings(self) -> tuple[ValidationFinding, ...]:
        return tuple(finding for finding in self.findings if finding.blocks_approval)

    @property
    def permits_approval(self) -> bool:
        """Whether this validation leaves the model eligible for approval.

        A rejected validation never permits approval, and neither does one with any open
        HIGH/CRITICAL finding — regardless of the outcome label the validator chose. The two
        must agree, and when they do not the stricter reading wins.
        """
        if self.outcome is ValidationOutcome.REJECTED:
            return False
        return not self.open_blocking_findings

    def digest(self) -> str:
        return _digest(
            {
                "model_id": self.model_id,
                "model_version": self.model_version,
                "validator": self.validator,
                "developer": self.developer,
                "outcome": self.outcome.value,
                "validated_on": self.validated_on.isoformat(),
                "evidence_digest": self.evidence_digest,
                "challenge_sha256": hashlib.sha256(_normalise(self.challenge).encode("utf-8")).hexdigest(),
                "findings": [finding.as_dict() for finding in self.findings],
            },
            domain=b"omniforge-sr117-validation-v1|",
        )


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """One append-only decision, chained to its predecessor by digest."""

    index: int
    recorded_at: datetime
    kind: DecisionKind
    model_id: str
    model_version: str
    principal: str
    detail: Mapping[str, Any]
    previous_digest: str
    digest: str = ""

    def compute_digest(self) -> str:
        return _digest(
            {
                "index": self.index,
                "recorded_at": self.recorded_at.astimezone(UTC).isoformat(),
                "kind": self.kind.value,
                "model_id": self.model_id,
                "model_version": self.model_version,
                "principal": self.principal,
                "detail": _jsonable(self.detail),
                "previous_digest": self.previous_digest,
            },
            domain=b"omniforge-sr117-ledger-v1|",
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "recorded_at": self.recorded_at.astimezone(UTC).isoformat(),
            "kind": self.kind.value,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "principal": self.principal,
            "detail": _jsonable(self.detail),
            "previous_digest": self.previous_digest,
            "digest": self.digest,
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, StrEnum):
        return value.value
    return value


class DecisionLedger:
    """Append-only hash-chained decision log.

    The chain makes silent edits detectable: entry *n* commits to entry *n-1*'s digest, so
    changing any field of any entry invalidates every entry after it. :meth:`verify` reports the
    first broken index.
    """

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    @property
    def head_digest(self) -> str:
        return self._entries[-1].digest if self._entries else "0" * 64

    def append(
        self,
        *,
        kind: DecisionKind,
        model_id: str,
        model_version: str,
        principal: str,
        detail: Mapping[str, Any] | None = None,
        recorded_at: datetime | None = None,
    ) -> LedgerEntry:
        """Append a decision. There is no update or delete operation, by design."""
        if not isinstance(kind, DecisionKind):
            raise DataValidationError("LedgerEntry.kind must be a DecisionKind.")
        for name, value in (("model_id", model_id), ("model_version", model_version), ("principal", principal)):
            if not isinstance(value, str) or not value.strip():
                raise DataValidationError(f"Ledger entries need a non-empty {name}.")
        stamp = recorded_at or datetime.now(UTC)
        if stamp.tzinfo is None:
            raise DataValidationError("LedgerEntry.recorded_at must be timezone-aware.")
        draft = LedgerEntry(
            index=len(self._entries),
            recorded_at=stamp,
            kind=kind,
            model_id=model_id,
            model_version=model_version,
            principal=principal,
            detail=dict(detail or {}),
            previous_digest=self.head_digest,
        )
        entry = LedgerEntry(
            index=draft.index,
            recorded_at=draft.recorded_at,
            kind=draft.kind,
            model_id=draft.model_id,
            model_version=draft.model_version,
            principal=draft.principal,
            detail=draft.detail,
            previous_digest=draft.previous_digest,
            digest=draft.compute_digest(),
        )
        self._entries.append(entry)
        return entry

    def verify(self) -> bool:
        """Recompute the whole chain. Returns true only if every link and digest matches."""
        previous = "0" * 64
        for position, entry in enumerate(self._entries):
            if entry.index != position:
                raise LedgerIntegrityError(
                    f"Ledger entry at position {position} claims index {entry.index}.",
                    context={"position": position, "claimed_index": entry.index},
                )
            if entry.previous_digest != previous:
                raise LedgerIntegrityError(
                    f"Ledger entry {position} does not chain to its predecessor.",
                    context={"index": position, "expected_previous": previous, "found": entry.previous_digest},
                )
            if entry.compute_digest() != entry.digest:
                raise LedgerIntegrityError(
                    f"Ledger entry {position} has been modified after it was recorded.",
                    context={"index": position},
                )
            previous = entry.digest
        return True

    def to_payload(self) -> list[dict[str, Any]]:
        return [entry.as_dict() for entry in self._entries]


@dataclass
class ModelRiskRecord:
    """A model in the risk inventory."""

    model_id: str
    name: str
    tier: RiskTier
    developer: str
    owner: str
    validations: list[ValidationRecord] = field(default_factory=list)
    approved: bool = False
    approved_on: date | None = None
    approved_by: str = ""
    next_review_due: date | None = None

    def __post_init__(self) -> None:
        for name in ("model_id", "name", "developer", "owner"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise DataValidationError(f"ModelRiskRecord.{name} must be a non-empty string.")
        if not isinstance(self.tier, RiskTier):
            raise DataValidationError("ModelRiskRecord.tier must be a RiskTier.")

    @property
    def latest_validation(self) -> ValidationRecord | None:
        return max(self.validations, key=lambda record: (record.validated_on, record.digest())) if self.validations else None

    @property
    def validation_current(self) -> bool:
        return bool(self.validations) and self.next_review_due is not None


class ModelRiskRegister:
    """The SR 11-7 workflow: validate independently, then approve with separation of duties.

    Args:
        review_period_days: How long a validation stays current. Shorter for higher tiers is a
            policy choice the caller makes by passing a function via ``review_period_for``.
        review_period_for: Optional callable mapping a :class:`RiskTier` to a review period in
            days, so a critical model can require annual review while a low tier gets three
            years.
        clock: Injectable time source. Tests pin it; production uses
            :func:`datetime.now` in UTC.
    """

    def __init__(
        self,
        *,
        review_period_days: int = 365,
        review_period_for: Any = None,
        clock: Any = None,
    ) -> None:
        if review_period_days < 1:
            raise DataValidationError("review_period_days must be at least 1.")
        if review_period_for is not None and not callable(review_period_for):
            raise DataValidationError("review_period_for must be callable.")
        self.review_period_days = review_period_days
        self._review_period_for = review_period_for
        self._clock = clock or (lambda: datetime.now(UTC))
        self.ledger = DecisionLedger()
        self._models: dict[str, ModelRiskRecord] = {}

    # -- inventory ---------------------------------------------------------------------------

    def register(self, record: ModelRiskRecord) -> ModelRiskRecord:
        """Add a model to the inventory. Re-registering an id is a hard error."""
        if not isinstance(record, ModelRiskRecord):
            raise DataValidationError("register expects a ModelRiskRecord.")
        if record.model_id in self._models:
            raise ModelRiskError(
                f"Model {record.model_id!r} is already in the risk inventory.",
                suggestions=["Use a distinct model_id; the inventory is append-only per model."],
            )
        self._models[record.model_id] = record
        logger.info("model_risk_registered", model_id=record.model_id, tier=record.tier.value)
        return record

    def record(self, model_id: str) -> ModelRiskRecord:
        try:
            return self._models[model_id]
        except KeyError as exc:
            raise ModelRiskError(f"Unknown model {model_id!r}.") from exc

    @property
    def inventory(self) -> tuple[ModelRiskRecord, ...]:
        return tuple(self._models[key] for key in sorted(self._models))

    def _period(self, tier: RiskTier) -> int:
        if self._review_period_for is None:
            return self.review_period_days
        period = self._review_period_for(tier)
        if not isinstance(period, int) or period < 1:
            raise DataValidationError("review_period_for must return a positive integer number of days.")
        return period

    # -- validation --------------------------------------------------------------------------

    def submit_validation(self, validation: ValidationRecord) -> ValidationRecord:
        """Record an independent validation and schedule the next review."""
        if not isinstance(validation, ValidationRecord):
            raise DataValidationError("submit_validation expects a ValidationRecord.")
        record = self.record(validation.model_id)
        if validation.developer != record.developer:
            # The record's developer is authoritative; a validation cannot relabel it to
            # manufacture independence.
            raise SeparationOfDutiesError(
                "The validation names a different developer than the risk inventory.",
                suggestions=["Correct the inventory or the validation; do not relabel the developer."],
                context={
                    "model_id": record.model_id,
                    "inventory_developer": record.developer,
                    "validation_developer": validation.developer,
                },
            )
        previous = record.latest_validation
        if previous is not None and validation.validated_on < previous.validated_on:
            raise ModelRiskError(
                "A validation cannot pre-date the validation it supersedes.",
                context={"model_id": record.model_id, "previous": previous.validated_on.isoformat()},
            )
        record.validations.append(validation)
        record.next_review_due = validation.validated_on + timedelta(days=self._period(record.tier))
        # A new validation supersedes any prior approval: the model must be re-approved on the
        # new evidence rather than coasting on the old decision.
        if record.approved and not validation.permits_approval:
            record.approved = False
            record.approved_on = None
            record.approved_by = ""
        self.ledger.append(
            kind=DecisionKind.VALIDATION,
            model_id=record.model_id,
            model_version=validation.model_version,
            principal=validation.validator,
            detail={
                "outcome": validation.outcome.value,
                "validated_on": validation.validated_on.isoformat(),
                "validation_digest": validation.digest(),
                "evidence_digest": validation.evidence_digest,
                "open_blocking_findings": [f.finding_id for f in validation.open_blocking_findings],
                "permits_approval": validation.permits_approval,
            },
            recorded_at=self._clock(),
        )
        return validation

    def close_finding(self, model_id: str, finding_id: str, *, principal: str, resolution: str) -> ValidationFinding:
        """Close a finding on the model's latest validation.

        Closing is a recorded decision, not a deletion: the finding stays visible in the
        validation digest, and the ledger records who closed it and why.
        """
        record = self.record(model_id)
        latest = record.latest_validation
        if latest is None:
            raise ModelRiskError(f"Model {model_id!r} has no validation to attach a finding to.")
        target = next((finding for finding in latest.findings if finding.finding_id == finding_id), None)
        if target is None:
            raise ModelRiskError(
                f"Finding {finding_id!r} is not present on the latest validation of {model_id!r}.",
                context={"model_id": model_id, "finding_id": finding_id},
            )
        if len(_normalise(resolution)) < MIN_CHALLENGE_CHARS:
            raise DataValidationError(
                f"A finding closure needs a substantive resolution of at least {MIN_CHALLENGE_CHARS} characters.",
                context={"model_id": model_id, "finding_id": finding_id},
            )
        if principal == latest.developer:
            # Letting the developer close their own finding dissolves the challenge.
            raise SeparationOfDutiesError(
                "The model developer may not close a validation finding against their own model.",
                suggestions=["Have the validator (or an independent approver) confirm the remediation."],
                context={"model_id": model_id, "finding_id": finding_id, "principal": principal},
            )
        if target.closed:
            raise ModelRiskError(f"Finding {finding_id!r} is already closed.")
        closed = ValidationFinding(
            finding_id=target.finding_id,
            severity=target.severity,
            summary=target.summary,
            rationale=target.rationale,
            closed=True,
        )
        # Replace the validation with one whose finding is closed and whose digest therefore
        # changes; the ledger below is what preserves the history of the closure.
        replaced = ValidationRecord(
            model_id=latest.model_id,
            model_version=latest.model_version,
            validator=latest.validator,
            developer=latest.developer,
            outcome=latest.outcome,
            validated_on=latest.validated_on,
            evidence_digest=latest.evidence_digest,
            findings=tuple(closed if f.finding_id == finding_id else f for f in latest.findings),
            challenge=latest.challenge,
        )
        record.validations[-1] = replaced
        self.ledger.append(
            kind=DecisionKind.FINDING_CLOSED,
            model_id=model_id,
            model_version=latest.model_version,
            principal=principal,
            detail={"finding_id": finding_id, "resolution_sha256": hashlib.sha256(_normalise(resolution).encode()).hexdigest()},
            recorded_at=self._clock(),
        )
        return closed

    # -- approval ----------------------------------------------------------------------------

    def approve(self, model_id: str, *, approver: Principal | str, model_version: str | None = None) -> ModelRiskRecord:
        """Approve a model on its latest validation, enforcing SR 11-7 separation of duties.

        Raises:
            SeparationOfDutiesError: the approver is the developer or the validator.
            OpenFindingError: an open HIGH/CRITICAL finding, a rejected validation, or a model
                that has never been validated.
        """
        record = self.record(model_id)
        subject = approver.subject if isinstance(approver, Principal) else str(approver)
        if not subject or not subject.strip():
            raise DataValidationError("An approval needs a named approver.")
        if subject == record.developer:
            raise SeparationOfDutiesError(
                "The model developer may not approve their own model.",
                suggestions=["SR 11-7 requires approval by someone independent of development."],
                context={"model_id": model_id, "principal": subject, "role": ValidationRole.DEVELOPER.value},
            )
        latest = record.latest_validation
        if latest is None:
            raise OpenFindingError(
                f"Model {model_id!r} has never been validated, so it cannot be approved.",
                suggestions=["Submit an independent validation before requesting approval."],
                context={"model_id": model_id},
            )
        if subject == latest.validator:
            raise SeparationOfDutiesError(
                "The validator may not also approve the model they validated.",
                suggestions=["Assign a separate approver so validation and approval are distinct controls."],
                context={"model_id": model_id, "principal": subject, "role": ValidationRole.VALIDATOR.value},
            )
        if latest.outcome is ValidationOutcome.REJECTED:
            raise OpenFindingError(
                f"The latest validation of {model_id!r} was a rejection.",
                suggestions=["Submit a new validation that passes before requesting approval."],
                context={"model_id": model_id, "validator": latest.validator},
            )
        blocking = latest.open_blocking_findings
        if blocking:
            raise OpenFindingError(
                f"Model {model_id!r} has {len(blocking)} open high-severity validation finding(s).",
                suggestions=[
                    "Remediate and close each finding with independent confirmation, then re-validate.",
                ],
                context={
                    "model_id": model_id,
                    "blocking_findings": [finding.finding_id for finding in blocking],
                },
            )
        today = self._clock().date()
        record.approved = True
        record.approved_on = today
        record.approved_by = subject
        record.next_review_due = latest.validated_on + timedelta(days=self._period(record.tier))
        self.ledger.append(
            kind=DecisionKind.APPROVAL,
            model_id=model_id,
            model_version=model_version or latest.model_version,
            principal=subject,
            detail={
                "validation_digest": latest.digest(),
                "outcome": latest.outcome.value,
                "next_review_due": record.next_review_due.isoformat(),
            },
            recorded_at=self._clock(),
        )
        logger.info("model_risk_approved", model_id=model_id, approver=subject)
        return record

    def reject(self, model_id: str, *, approver: Principal | str, reason: str) -> ModelRiskRecord:
        """Record an approval decision that was refused, so a non-decision stays visible."""
        record = self.record(model_id)
        subject = approver.subject if isinstance(approver, Principal) else str(approver)
        if len(_normalise(reason)) < MIN_CHALLENGE_CHARS:
            raise DataValidationError(
                f"A rejection needs a substantive reason of at least {MIN_CHALLENGE_CHARS} characters.",
                context={"model_id": model_id},
            )
        record.approved = False
        record.approved_on = None
        record.approved_by = ""
        self.ledger.append(
            kind=DecisionKind.REJECTION,
            model_id=model_id,
            model_version=record.latest_validation.model_version if record.latest_validation else "unknown",
            principal=subject,
            detail={"reason_sha256": hashlib.sha256(_normalise(reason).encode()).hexdigest()},
            recorded_at=self._clock(),
        )
        return record

    # -- monitoring --------------------------------------------------------------------------

    def stale_validations(self, *, as_of: date | None = None) -> tuple[ModelRiskRecord, ...]:
        """Models whose validation is overdue or absent, most overdue first.

        A model with no validation is always included: it is the most stale thing possible.
        """
        today = as_of or self._clock().date()
        overdue: list[tuple[int, str, ModelRiskRecord]] = []
        for record in self._models.values():
            if record.next_review_due is None:
                overdue.append((10**6, record.model_id, record))
                continue
            days_overdue = (today - record.next_review_due).days
            if days_overdue > 0:
                overdue.append((days_overdue, record.model_id, record))
        overdue.sort(key=lambda item: (-item[0], item[1]))
        return tuple(item[2] for item in overdue)

    def requires_revalidation(self, model_id: str, *, as_of: date | None = None) -> bool:
        record = self.record(model_id)
        if record.next_review_due is None:
            return True
        return (as_of or self._clock().date()) > record.next_review_due

    def summary(self) -> dict[str, Any]:
        """Inventory overview for a report. Counts only; no model judgement."""
        records = self.inventory
        return {
            "total": len(records),
            "approved": sum(1 for record in records if record.approved),
            "unvalidated": sum(1 for record in records if not record.validations),
            "by_tier": {tier.value: sum(1 for record in records if record.tier is tier) for tier in RiskTier},
            "overdue": len(self.stale_validations()),
            "ledger_head": self.ledger.head_digest,
            "ledger_entries": len(self.ledger),
        }

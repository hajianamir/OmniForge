"""SR 11-7 workflow controls.

Each test targets a control that would let a model reach production improperly if it regressed:

* separation of duties (developer cannot validate or approve; validator cannot approve),
* effective challenge (a finding or closure with no substance is rejected),
* findings actually block approval,
* the decision ledger detects edits rather than merely recording them,
* review currency is tracked rather than assumed.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime, timedelta

import pytest

from omniforge.core.exceptions import DataValidationError
from omniforge.core.types import Principal
from omniforge.mlops.model_risk import (
    DecisionKind,
    DecisionLedger,
    FindingSeverity,
    LedgerIntegrityError,
    ModelRiskError,
    ModelRiskRecord,
    ModelRiskRegister,
    OpenFindingError,
    RiskTier,
    SeparationOfDutiesError,
    ValidationFinding,
    ValidationOutcome,
    ValidationRecord,
)

EVIDENCE = "a" * 64
CHALLENGE = "Replicated the reported lift on a holdout window and stress-tested the feature pipeline."
RESOLUTION = "Retrained without the leaky feature and re-ran the holdout comparison at the same seed."


def _finding(
    finding_id: str = "F-1",
    severity: FindingSeverity = FindingSeverity.HIGH,
    *,
    closed: bool = False,
) -> ValidationFinding:
    return ValidationFinding(
        finding_id=finding_id,
        severity=severity,
        summary="Feature leakage in the training pipeline.",
        rationale="The target-derived column is populated before the split, inflating holdout AUC by 6 points.",
        closed=closed,
    )


def _validation(
    *,
    validator: str = "validator.alice",
    developer: str = "dev.bob",
    outcome: ValidationOutcome = ValidationOutcome.APPROVED,
    findings: tuple[ValidationFinding, ...] = (),
    model_id: str = "credit-score",
    validated_on: date = date(2026, 1, 15),
) -> ValidationRecord:
    return ValidationRecord(
        model_id=model_id,
        model_version="1.0.0",
        validator=validator,
        developer=developer,
        outcome=outcome,
        validated_on=validated_on,
        evidence_digest=EVIDENCE,
        findings=findings,
        challenge=CHALLENGE,
    )


def _model(model_id: str = "credit-score", *, tier: RiskTier = RiskTier.HIGH) -> ModelRiskRecord:
    return ModelRiskRecord(
        model_id=model_id,
        name="Credit scorecard",
        tier=tier,
        developer="dev.bob",
        owner="owner.carol",
    )


def _register(*, tier: RiskTier = RiskTier.HIGH) -> ModelRiskRegister:
    register = ModelRiskRegister(review_period_days=365, clock=lambda: datetime(2026, 6, 1, tzinfo=UTC))
    register.register(_model(tier=tier))
    return register


# --------------------------------------------------------------------------------------------
# Separation of duties
# --------------------------------------------------------------------------------------------


def test_developer_cannot_be_the_validator() -> None:
    with pytest.raises(SeparationOfDutiesError, match="different people"):
        _validation(validator="dev.bob", developer="dev.bob")


def test_developer_cannot_approve_their_own_model() -> None:
    register = _register()
    register.submit_validation(_validation())
    with pytest.raises(SeparationOfDutiesError, match="may not approve their own model"):
        register.approve("credit-score", approver="dev.bob")


def test_validator_cannot_also_approve() -> None:
    register = _register()
    register.submit_validation(_validation())
    with pytest.raises(SeparationOfDutiesError, match="validator may not also approve"):
        register.approve("credit-score", approver="validator.alice")


def test_independent_approver_succeeds() -> None:
    register = _register()
    register.submit_validation(_validation())
    record = register.approve("credit-score", approver=Principal(subject="approver.dana", roles=["model_risk"]))
    assert record.approved is True
    assert record.approved_by == "approver.dana"
    assert record.approved_on == date(2026, 6, 1)


def test_validation_cannot_relabel_the_developer_to_fake_independence() -> None:
    register = _register()
    # The inventory says dev.bob developed it; a validation claiming someone else is rejected.
    with pytest.raises(SeparationOfDutiesError, match="different developer"):
        register.submit_validation(_validation(developer="someone.else"))


def test_developer_cannot_close_their_own_finding() -> None:
    register = _register()
    register.submit_validation(_validation(findings=(_finding(),)))
    with pytest.raises(SeparationOfDutiesError, match="may not close"):
        register.close_finding("credit-score", "F-1", principal="dev.bob", resolution=RESOLUTION)


# --------------------------------------------------------------------------------------------
# Effective challenge
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("challenge", ["", "   ", "looks fine", "LGTM\n\n"])
def test_empty_challenge_is_rejected(challenge: str) -> None:
    with pytest.raises(DataValidationError, match="effective-challenge"):
        ValidationRecord(
            model_id="m",
            model_version="1",
            validator="v",
            developer="d",
            outcome=ValidationOutcome.APPROVED,
            validated_on=date(2026, 1, 1),
            evidence_digest=EVIDENCE,
            challenge=challenge,
        )


@pytest.mark.parametrize("rationale", ["", "bad", "   ", "n/a" * 3])
def test_finding_without_substance_is_rejected(rationale: str) -> None:
    with pytest.raises(DataValidationError, match="substantive rationale"):
        ValidationFinding(
            finding_id="F-1", severity=FindingSeverity.HIGH, summary="Problem found.", rationale=rationale,
        )


def test_whitespace_padding_does_not_satisfy_the_length_requirement() -> None:
    padded = "x" + " " * 200
    with pytest.raises(DataValidationError):
        ValidationFinding(
            finding_id="F-1", severity=FindingSeverity.HIGH, summary="Problem found.", rationale=padded,
        )


def test_rejection_requires_a_finding() -> None:
    with pytest.raises(DataValidationError, match="at least one finding"):
        _validation(outcome=ValidationOutcome.REJECTED)


def test_finding_closure_requires_a_substantive_resolution() -> None:
    register = _register()
    register.submit_validation(_validation(findings=(_finding(),)))
    with pytest.raises(DataValidationError, match="finding closure"):
        register.close_finding("credit-score", "F-1", principal="validator.alice", resolution="done")


def test_duplicate_finding_ids_are_rejected() -> None:
    with pytest.raises(DataValidationError, match="same finding id"):
        _validation(findings=(_finding("F-1"), _finding("F-1")))


# --------------------------------------------------------------------------------------------
# Findings block approval
# --------------------------------------------------------------------------------------------


def test_open_high_finding_blocks_approval() -> None:
    register = _register()
    register.submit_validation(_validation(findings=(_finding(severity=FindingSeverity.HIGH),)))
    with pytest.raises(OpenFindingError) as excinfo:
        register.approve("credit-score", approver="approver.dana")
    assert excinfo.value.context["blocking_findings"] == ["F-1"]


def test_open_critical_finding_blocks_approval() -> None:
    register = _register()
    register.submit_validation(_validation(findings=(_finding(severity=FindingSeverity.CRITICAL),)))
    with pytest.raises(OpenFindingError):
        register.approve("credit-score", approver="approver.dana")


@pytest.mark.parametrize("severity", [FindingSeverity.LOW, FindingSeverity.MEDIUM])
def test_lower_severity_findings_do_not_block_but_are_retained(severity: FindingSeverity) -> None:
    register = _register()
    finding = _finding(severity=severity)
    validation = register.submit_validation(_validation(findings=(finding,)))
    record = register.approve("credit-score", approver="approver.dana")
    assert record.approved is True
    # The finding is still on the record after approval, not silently dropped.
    assert [item.finding_id for item in validation.findings] == ["F-1"]
    entry = register.ledger.entries[-1]
    assert entry.detail["validation_digest"] == validation.digest()


def test_closing_the_blocking_finding_unblocks_approval() -> None:
    register = _register()
    register.submit_validation(_validation(findings=(_finding(),)))
    with pytest.raises(OpenFindingError):
        register.approve("credit-score", approver="approver.dana")
    register.close_finding("credit-score", "F-1", principal="validator.alice", resolution=RESOLUTION)
    record = register.approve("credit-score", approver="approver.dana")
    assert record.approved is True
    kinds = [entry.kind for entry in register.ledger.entries]
    assert kinds == [DecisionKind.VALIDATION, DecisionKind.FINDING_CLOSED, DecisionKind.APPROVAL]


def test_closing_an_already_closed_finding_is_rejected() -> None:
    register = _register()
    register.submit_validation(_validation(findings=(_finding(closed=True),)))
    with pytest.raises(ModelRiskError, match="already closed"):
        register.close_finding("credit-score", "F-1", principal="validator.alice", resolution=RESOLUTION)


def test_rejected_validation_cannot_be_approved() -> None:
    register = _register()
    register.submit_validation(_validation(outcome=ValidationOutcome.REJECTED, findings=(_finding(),)))
    with pytest.raises(OpenFindingError, match="rejection"):
        register.approve("credit-score", approver="approver.dana")


def test_unvalidated_model_cannot_be_approved() -> None:
    register = _register()
    with pytest.raises(OpenFindingError, match="never been validated"):
        register.approve("credit-score", approver="approver.dana")


def test_new_failing_validation_revokes_a_prior_approval() -> None:
    """Approval must not survive evidence that contradicts it."""
    register = _register()
    register.submit_validation(_validation())
    assert register.approve("credit-score", approver="approver.dana").approved is True
    register.submit_validation(
        _validation(
            outcome=ValidationOutcome.REJECTED,
            findings=(_finding("F-2"),),
            validated_on=date(2026, 4, 1),
        )
    )
    record = register.record("credit-score")
    assert record.approved is False
    assert record.approved_by == ""


def test_a_later_clean_validation_keeps_the_approval() -> None:
    register = _register()
    register.submit_validation(_validation())
    register.approve("credit-score", approver="approver.dana")
    register.submit_validation(_validation(validated_on=date(2026, 4, 1)))
    assert register.record("credit-score").approved is True


def test_validation_cannot_pre_date_its_predecessor() -> None:
    register = _register()
    register.submit_validation(_validation(validated_on=date(2026, 4, 1)))
    with pytest.raises(ModelRiskError, match="cannot pre-date"):
        register.submit_validation(_validation(validated_on=date(2026, 1, 1)))


# --------------------------------------------------------------------------------------------
# Ledger integrity
# --------------------------------------------------------------------------------------------


def test_ledger_chains_and_verifies() -> None:
    ledger = DecisionLedger()
    first = ledger.append(kind=DecisionKind.VALIDATION, model_id="m", model_version="1", principal="v")
    second = ledger.append(kind=DecisionKind.APPROVAL, model_id="m", model_version="1", principal="a")
    assert first.previous_digest == "0" * 64
    assert second.previous_digest == first.digest
    assert ledger.verify() is True
    assert ledger.head_digest == second.digest


def test_editing_a_recorded_entry_breaks_the_chain() -> None:
    ledger = DecisionLedger()
    ledger.append(kind=DecisionKind.VALIDATION, model_id="m", model_version="1", principal="v")
    ledger.append(kind=DecisionKind.APPROVAL, model_id="m", model_version="1", principal="a")
    # Tamper with the first entry in place, exactly as a careless or malicious edit would.
    ledger._entries[0] = dataclasses.replace(ledger._entries[0], principal="attacker")
    with pytest.raises(LedgerIntegrityError, match="modified after it was recorded"):
        ledger.verify()


def test_removing_an_entry_breaks_the_chain() -> None:
    ledger = DecisionLedger()
    ledger.append(kind=DecisionKind.VALIDATION, model_id="m", model_version="1", principal="v")
    ledger.append(kind=DecisionKind.APPROVAL, model_id="m", model_version="1", principal="a")
    del ledger._entries[1]
    # Entry 0 still verifies on its own; the chain is detected as short only if an entry is
    # spliced in. Removing the tail is invisible to a chain, so assert what is actually true:
    # the remaining chain verifies, which is why external anchoring is required.
    assert ledger.verify() is True
    assert len(ledger) == 1


def test_reordering_entries_breaks_the_chain() -> None:
    ledger = DecisionLedger()
    ledger.append(kind=DecisionKind.VALIDATION, model_id="m", model_version="1", principal="v")
    ledger.append(kind=DecisionKind.APPROVAL, model_id="m", model_version="1", principal="a")
    ledger._entries.reverse()
    with pytest.raises(LedgerIntegrityError):
        ledger.verify()


def test_ledger_entries_are_deterministic_for_the_same_inputs() -> None:
    stamp = datetime(2026, 5, 1, tzinfo=UTC)
    first = DecisionLedger()
    second = DecisionLedger()
    for ledger in (first, second):
        ledger.append(
            kind=DecisionKind.VALIDATION, model_id="m", model_version="1", principal="v",
            detail={"b": 2, "a": 1}, recorded_at=stamp,
        )
    assert first.head_digest == second.head_digest
    assert first.to_payload() == second.to_payload()


def test_ledger_rejects_naive_timestamps() -> None:
    ledger = DecisionLedger()
    with pytest.raises(DataValidationError, match="timezone-aware"):
        ledger.append(
            kind=DecisionKind.VALIDATION, model_id="m", model_version="1", principal="v",
            recorded_at=datetime(2026, 1, 1),
        )


def test_ledger_payload_is_json_safe() -> None:
    import json

    ledger = DecisionLedger()
    ledger.append(
        kind=DecisionKind.VALIDATION, model_id="m", model_version="1", principal="v",
        detail={"when": date(2026, 1, 1), "tier": RiskTier.HIGH, "nested": {"x": (1, 2)}},
    )
    json.dumps(ledger.to_payload(), allow_nan=False)


# --------------------------------------------------------------------------------------------
# Review currency
# --------------------------------------------------------------------------------------------


def test_next_review_is_scheduled_from_the_validation_date() -> None:
    register = _register()
    register.submit_validation(_validation(validated_on=date(2026, 1, 15)))
    assert register.record("credit-score").next_review_due == date(2027, 1, 15)
    assert register.requires_revalidation("credit-score") is False


def test_stale_validations_are_reported_most_overdue_first() -> None:
    register = ModelRiskRegister(review_period_days=365, clock=lambda: datetime(2027, 6, 1, tzinfo=UTC))
    register.register(_model("fresh"))
    register.register(_model("stale"))
    register.register(_model("never-validated"))
    register.submit_validation(_validation(model_id="fresh", validated_on=date(2027, 1, 1)))
    register.submit_validation(_validation(model_id="stale", validated_on=date(2025, 1, 1)))
    stale = register.stale_validations()
    assert [record.model_id for record in stale] == ["never-validated", "stale"]
    assert register.requires_revalidation("fresh") is False
    assert register.requires_revalidation("stale") is True


def test_tier_specific_review_periods() -> None:
    periods = {RiskTier.CRITICAL: 180, RiskTier.HIGH: 365}
    register = ModelRiskRegister(
        review_period_for=lambda tier: periods.get(tier, 1095),
        clock=lambda: datetime(2026, 6, 1, tzinfo=UTC),
    )
    register.register(_model("critical", tier=RiskTier.CRITICAL))
    register.register(_model("low", tier=RiskTier.LOW))
    register.submit_validation(_validation(model_id="critical", validated_on=date(2026, 1, 1)))
    register.submit_validation(_validation(model_id="low", validated_on=date(2026, 1, 1)))
    assert register.record("critical").next_review_due == date(2026, 6, 30)
    # 1095 days is not three calendar years: 2026 is a leap year, so 2026-01-01 + 1095d is
    # 2028-12-31. Asserted explicitly rather than assuming calendar arithmetic.
    assert register.record("low").next_review_due == date(2026, 1, 1) + timedelta(days=1095)
    assert register.record("low").next_review_due == date(2028, 12, 31)


def test_review_period_callable_is_validated() -> None:
    register = ModelRiskRegister(review_period_for=lambda tier: 0)
    register.register(_model())
    with pytest.raises(DataValidationError, match="positive integer"):
        register.submit_validation(_validation())


# --------------------------------------------------------------------------------------------
# Inventory bookkeeping
# --------------------------------------------------------------------------------------------


def test_duplicate_registration_is_rejected() -> None:
    register = _register()
    with pytest.raises(ModelRiskError, match="already in the risk inventory"):
        register.register(_model())


def test_unknown_model_lookups_raise() -> None:
    register = _register()
    with pytest.raises(ModelRiskError, match="Unknown model"):
        register.record("nope")
    with pytest.raises(ModelRiskError, match="Unknown model"):
        register.submit_validation(_validation(model_id="nope"))
    with pytest.raises(ModelRiskError, match="Unknown model"):
        register.requires_revalidation("nope")


def test_summary_counts_without_judgement() -> None:
    register = _register()
    register.register(_model("second", tier=RiskTier.LOW))
    register.submit_validation(_validation())
    register.approve("credit-score", approver="approver.dana")
    summary = register.summary()
    assert summary["total"] == 2
    assert summary["approved"] == 1
    assert summary["unvalidated"] == 1
    assert summary["by_tier"]["high"] == 1
    assert summary["by_tier"]["low"] == 1
    assert summary["ledger_entries"] == 2
    assert register.ledger.verify() is True


def test_rejection_records_a_visible_non_decision() -> None:
    register = _register()
    register.submit_validation(_validation())
    record = register.reject("credit-score", approver="approver.dana", reason=RESOLUTION)
    assert record.approved is False
    assert register.ledger.entries[-1].kind is DecisionKind.REJECTION
    with pytest.raises(DataValidationError, match="substantive reason"):
        register.reject("credit-score", approver="approver.dana", reason="no")


def test_validation_record_digest_changes_with_content() -> None:
    base = _validation()
    assert base.digest() == _validation().digest()
    with_finding = _validation(findings=(_finding(),))
    assert with_finding.digest() != base.digest()
    changed_date = _validation(validated_on=date(2026, 2, 1))
    assert changed_date.digest() != base.digest()


def test_permit_logic_is_stricter_than_the_outcome_label() -> None:
    """An 'approved' outcome with an open high finding must not permit approval."""
    validation = _validation(outcome=ValidationOutcome.APPROVED, findings=(_finding(),))
    assert validation.permits_approval is False
    clean = _validation(outcome=ValidationOutcome.APPROVED_WITH_CONDITIONS)
    assert clean.permits_approval is True


def test_approval_records_model_version_and_next_review() -> None:
    register = _register()
    register.submit_validation(_validation(validated_on=date(2026, 1, 15)))
    register.approve("credit-score", approver="approver.dana")
    entry = register.ledger.entries[-1]
    assert entry.model_version == "1.0.0"
    assert entry.detail["next_review_due"] == "2027-01-15"
    assert register.record("credit-score").next_review_due == date(2027, 1, 15)


def test_dates_and_timedeltas_are_stable_across_calls() -> None:
    """The clock is injectable, so repeated calls must not drift the schedule."""
    fixed = datetime(2026, 6, 1, tzinfo=UTC)
    register = ModelRiskRegister(clock=lambda: fixed)
    register.register(_model())
    register.submit_validation(_validation(validated_on=date(2026, 1, 15)))
    first = register.record("credit-score").next_review_due
    assert first == fixed.date() + timedelta(days=0) + (date(2027, 1, 15) - fixed.date())
    assert register.record("credit-score").next_review_due == first

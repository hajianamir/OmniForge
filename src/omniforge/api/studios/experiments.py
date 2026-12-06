"""Owner-isolated Workbench experimentation endpoints (Studio 04)."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from datetime import datetime
from pathlib import Path as FilePath
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import UUID4, AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, field_validator
from pydantic_core import PydanticCustomError

from omniforge.api.auth import require_permission
from omniforge.config.settings import get_settings
from omniforge.core.exceptions import DataValidationError, SecurityError
from omniforge.core.security import _resolve_or_persist_secret
from omniforge.core.types import Principal
from omniforge.evaluation.bayesian_experiment import BayesianABResult, bayesian_ab_test
from omniforge.evaluation.sequential import (
    BernoulliConfidenceSequence,
    BernoulliSPRTResult,
    bernoulli_confidence_sequence,
    bernoulli_sprt,
)
from omniforge.experiments import ExperimentDesign, ExperimentLedger, SequentialMonitoringPlan, sample_ratio_mismatch
from omniforge.experiments.cuped import (
    MAX_CUPED_ASSIGNMENTS,
    MAX_CUPED_COVARIATE,
    MAX_CUPED_HISTORY,
    CupedContrast,
    CupedRegistration,
    HistoricalPair,
    compute_cuped,
)
from omniforge.experiments.ledger import ExperimentConflictError, ExperimentEvent, ExperimentStorageError
from omniforge.experiments.monitoring import (
    MAX_MONITORING_ERROR,
    MAX_MONITORING_TRIALS,
    MIN_MONITORING_ERROR,
    MIN_MONITORING_PROBABILITY,
)

router = APIRouter(prefix="/s04/experiments")
_CUTOFF_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})", re.ASCII)
_ID_PATTERN = r"^[a-z][a-z0-9-]{0,63}$"
Identifier = Annotated[str, Field(pattern=_ID_PATTERN, max_length=64)]
ExperimentID = Annotated[str, Path(pattern=_ID_PATTERN, max_length=64)]
ReadPrincipal = Annotated[Principal, Depends(require_permission("data:read"))]
WritePrincipal = Annotated[Principal, Depends(require_permission("data:write"))]
_KEY_ENV = "OMNIFORGE_EXPERIMENT_ASSIGNMENT_KEY"


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Allocation(_Request):
    arm: Identifier
    weight: Annotated[int, Field(strict=True, ge=1, le=10000)]


ErrorRate = Annotated[float, Field(strict=True, ge=MIN_MONITORING_ERROR, le=MAX_MONITORING_ERROR)]
Probability = Annotated[float, Field(strict=True, ge=MIN_MONITORING_PROBABILITY, le=1 - MIN_MONITORING_PROBABILITY)]


class _MonitoringRequest(_Request):
    arm: Identifier
    max_trials: Annotated[int, Field(strict=True, ge=1, le=MAX_MONITORING_TRIALS)]
    alpha: ErrorRate


class ConfidenceSequenceRequest(_MonitoringRequest):
    method: Literal["confidence_sequence"]


class SPRTRequest(_MonitoringRequest):
    method: Literal["sprt"]
    beta: ErrorRate
    null_probability: Probability
    alternative_probability: Probability


MonitoringRequest = Annotated[ConfidenceSequenceRequest | SPRTRequest, Field(discriminator="method")]


CovariateValue = Annotated[float, Field(strict=True, ge=-MAX_CUPED_COVARIATE, le=MAX_CUPED_COVARIATE)]
BinaryOutcome = Annotated[int, Field(strict=True, ge=0, le=1)]


class CupedPairRequest(_Request):
    unit_ref: UUID4
    covariate: CovariateValue
    outcome: BinaryOutcome


class CupedRequest(_Request):
    covariate_name: Annotated[str, Field(min_length=1, max_length=96)]
    closed_at: AwareDatetime
    target_assignments: Annotated[int, Field(strict=True, ge=4, le=MAX_CUPED_ASSIGNMENTS)]
    confidence: Annotated[float, Field(strict=True, gt=0.5, lt=1)] = 0.95
    historical: Annotated[list[CupedPairRequest], Field(min_length=3, max_length=MAX_CUPED_HISTORY)]
    confirmed_history: StrictBool

    @field_validator("closed_at", mode="before")
    @classmethod
    def _explicit_time(cls, value: object) -> object:
        if not isinstance(value, str) or not _CUTOFF_PATTERN.fullmatch(value):
            raise PydanticCustomError("invalid_historical_cutoff", "Send an ISO timestamp with seconds and an explicit time zone.")
        return value


class ExperimentRequest(_Request):
    experiment_id: Identifier
    allocations: Annotated[list[Allocation], Field(min_length=2, max_length=10)]
    monitoring: MonitoringRequest | None = None
    cuped: CupedRequest | None = None


class UnitRequest(_Request):
    unit_ref: UUID4


class OutcomeRequest(UnitRequest):
    value: BinaryOutcome


class CovariateRequest(UnitRequest):
    value: CovariateValue


class CovariateReceipt(BaseModel):
    captured_at: datetime


class CupedUnavailable(BaseModel):
    status: Literal["not_configured"] = "not_configured"


class CupedResponse(BaseModel):
    status: Literal["enrolling", "awaiting_outcomes", "insufficient_arm_size", "unavailable_precision", "evaluated"]
    covariate_name: str
    closed_at: datetime
    target_assignments: int
    confidence: float
    reference_rows: int
    coefficient: float
    center: float
    assigned: int
    observed: int
    result: CupedContrast | None = None


class BayesianRequest(_Request):
    practical_margin: Annotated[float, Field(ge=0, le=1)] = 0
    credibility: Annotated[float, Field(gt=0, lt=1)] = 0.95


class DesignResponse(BaseModel):
    experiment_id: str
    allocations: tuple[Allocation, ...]


class DesignPage(BaseModel):
    experiments: tuple[DesignResponse, ...]
    next_after: str | None


class SRMResponse(BaseModel):
    status: Literal["evaluated", "insufficient", "awaiting_cuped_horizon"]
    assigned: int
    expected_counts: tuple[float, ...]
    p_value: float | None


class ArmCountResponse(BaseModel):
    arm: str
    assigned: int
    observed: int
    successes: int | None


class SummaryResponse(BaseModel):
    design: DesignResponse
    arms: tuple[ArmCountResponse, ...]
    sample_ratio: SRMResponse


class EventResponse(BaseModel):
    sequence: int
    arm: str
    kind: Literal["assignment", "outcome"]
    event_time: datetime
    value: int | None


class BayesianResponse(BaseModel):
    first_arm: str
    second_arm: str
    observed: tuple[int, int]
    result: BayesianABResult


class MonitoringUnavailable(BaseModel):
    method: Literal["not_configured"] = "not_configured"


class _MonitoringResponse(BaseModel):
    arm: str
    max_trials: int
    prefix_trials: int
    prefix_state: Literal["accepting", "blocked_by_missing_outcome", "trial_limit_reached"]


class ConfidenceSequenceResponse(_MonitoringResponse):
    method: Literal["confidence_sequence"] = "confidence_sequence"
    alpha: float
    result: BernoulliConfidenceSequence


class SPRTResponse(_MonitoringResponse):
    method: Literal["sprt"] = "sprt"
    result: BernoulliSPRTResult


MonitoringResponse = Annotated[
    MonitoringUnavailable | ConfidenceSequenceResponse | SPRTResponse, Field(discriminator="method"),
]


def _scope(principal: Principal) -> tuple[FilePath, bytes]:
    if not principal.tenant_id or not principal.subject:
        raise HTTPException(status_code=403, detail="A tenant and subject are required for experiment access.")
    identity = json.dumps([principal.tenant_id, principal.subject], ensure_ascii=True, separators=(",", ":")).encode()
    slug = hashlib.sha256(b"workbench-experiments-v1\0" + identity).hexdigest()
    root = get_settings().paths.workspace_dir.resolve()
    path = root / "workbench_experiments" / slug / "ledger.sqlite3"
    if path.resolve() != path:
        raise HTTPException(status_code=503, detail="Experiment storage is not available.")
    return path, identity


def _assignment_key(identity: bytes) -> bytes:
    try:
        seed = _resolve_or_persist_secret(key_name="workbench_experiment_assignment", explicit=None, env_vars=(_KEY_ENV,))
    except SecurityError as exc:
        raise HTTPException(status_code=503, detail="Experiment assignment key is not configured.") from exc
    if len(seed) < 32:
        raise HTTPException(status_code=503, detail="Experiment assignment key is not configured.")
    return hmac.digest(seed, b"workbench-experiment-owner-v1\0" + identity, "sha256")


def _load(principal: Principal, experiment_id: str) -> tuple[ExperimentDesign, ExperimentLedger]:
    path, identity = _scope(principal)
    design = ExperimentLedger.get_design(path, experiment_id)
    if design is None:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    try:
        return design, ExperimentLedger(path, design, key=_assignment_key(identity), create=False)
    except ExperimentConflictError as exc:
        raise HTTPException(status_code=503, detail="Experiment assignment key does not match the registered ledger.") from exc


def _design_response(design: ExperimentDesign) -> DesignResponse:
    return DesignResponse(experiment_id=design.experiment_id,
                          allocations=tuple(Allocation(arm=arm, weight=weight) for arm, weight in design.allocations))


def _event_response(event: ExperimentEvent) -> EventResponse:
    # Events disclose neither the original reference nor the stored HMAC token.
    return EventResponse(sequence=event.sequence, arm=event.arm, kind=event.kind,
                         event_time=event.event_time, value=event.value)


@router.get("", response_model=DesignPage)
def list_experiments(
    principal: ReadPrincipal,
    after: Annotated[str, Query(pattern=_ID_PATTERN, max_length=64)] | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> DesignPage:
    path, _ = _scope(principal)
    designs = ExperimentLedger.list_designs(path, after=after or "", limit=limit + 1)
    return DesignPage(experiments=tuple(_design_response(d) for d in designs[:limit]),
                      next_after=designs[limit - 1].experiment_id if len(designs) > limit else None)


@router.post("", response_model=DesignResponse)
def register_experiment(body: ExperimentRequest, principal: WritePrincipal) -> DesignResponse:
    design = ExperimentDesign(body.experiment_id, tuple((a.arm, a.weight) for a in body.allocations))
    options = body.monitoring
    monitoring = None
    if options is not None:
        if options.arm not in dict(design.allocations):
            raise HTTPException(status_code=422, detail="The monitoring arm must be in the registered allocation.")
        if isinstance(options, SPRTRequest):
            if options.null_probability == options.alternative_probability:
                raise HTTPException(status_code=422, detail="SPRT requires distinct null and alternative probabilities.")
            monitoring = SequentialMonitoringPlan(options.arm, options.method, options.max_trials, options.alpha,
                                                  options.beta, options.null_probability, options.alternative_probability)
        else:
            monitoring = SequentialMonitoringPlan(options.arm, options.method, options.max_trials, options.alpha)
    cuped = None
    if body.cuped is not None:
        setup = body.cuped
        if monitoring is not None or not setup.confirmed_history or len(design.allocations) != 2:
            raise HTTPException(status_code=422, detail="Confirm the separate historical cohort and register exactly two arms without sequential monitoring for CUPED.")
        cuped = CupedRegistration(setup.covariate_name, setup.closed_at, setup.target_assignments, setup.confidence,
                                  tuple(HistoricalPair(str(r.unit_ref), r.covariate, r.outcome) for r in setup.historical))
    path, identity = _scope(principal)
    key = _assignment_key(identity)
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        raise HTTPException(status_code=503, detail="Experiment storage is not available.") from exc
    try:
        ExperimentLedger(path, design, key=key, monitoring=monitoring, cuped=cuped)
    except ExperimentConflictError as exc:
        raise HTTPException(status_code=409, detail=exc.message) from exc
    except ExperimentStorageError:
        raise
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc
    except OverflowError as exc:
        raise HTTPException(status_code=422, detail="The historical cutoff is outside the supported UTC date range.") from exc
    return _design_response(design)


@router.get("/{experiment_id}", response_model=SummaryResponse)
def experiment_summary(experiment_id: ExperimentID, principal: ReadPrincipal) -> SummaryResponse:
    design, ledger = _load(principal, experiment_id)
    snapshot = ledger.summary_snapshot()
    arms = snapshot.arms
    total = sum(a.assigned for a in arms)
    weights = sum(weight for _, weight in design.allocations)
    expected = tuple(total * w / weights for _, w in design.allocations)
    target = snapshot.cuped_target
    waiting = target is not None and sum(a.observed for a in arms) < target
    if waiting:
        ratio = SRMResponse(status="awaiting_cuped_horizon", assigned=total, expected_counts=expected, p_value=None)
    elif min(expected) >= 5:
        ratio = SRMResponse(status="evaluated", assigned=total, expected_counts=expected,
                            p_value=sample_ratio_mismatch(design, {a.arm: a.assigned for a in arms}).p_value)
    else:
        ratio = SRMResponse(status="insufficient", assigned=total, expected_counts=expected, p_value=None)
    return SummaryResponse(design=_design_response(design), sample_ratio=ratio,
                           arms=tuple(ArmCountResponse(arm=a.arm, assigned=a.assigned, observed=a.observed,
                                                       successes=None if waiting else a.successes) for a in arms))


@router.post("/{experiment_id}/assignment", response_model=EventResponse)
def assign_unit(experiment_id: ExperimentID, body: UnitRequest, principal: WritePrincipal) -> EventResponse:
    _, ledger = _load(principal, experiment_id)
    try:
        return _event_response(ledger.assign(str(body.unit_ref)))
    except ExperimentConflictError as exc:
        raise HTTPException(status_code=409, detail=exc.message) from exc


@router.post("/{experiment_id}/outcome", response_model=EventResponse)
def record_outcome(experiment_id: ExperimentID, body: OutcomeRequest, principal: WritePrincipal) -> EventResponse:
    _, ledger = _load(principal, experiment_id)
    try:
        return _event_response(ledger.record_outcome(str(body.unit_ref), body.value))
    except ExperimentConflictError as exc:
        raise HTTPException(status_code=409, detail=exc.message) from exc


@router.post("/{experiment_id}/cuped/covariate", response_model=CovariateReceipt)
def capture_cuped_covariate(experiment_id: ExperimentID, body: CovariateRequest, principal: WritePrincipal) -> CovariateReceipt:
    _, ledger = _load(principal, experiment_id)
    try:
        return CovariateReceipt(captured_at=ledger.capture_covariate(str(body.unit_ref), body.value))
    except ExperimentConflictError as exc:
        raise HTTPException(status_code=409, detail=exc.message) from exc


@router.get("/{experiment_id}/cuped", response_model=CupedUnavailable | CupedResponse)
def cuped_report(experiment_id: ExperimentID, principal: ReadPrincipal) -> CupedUnavailable | CupedResponse:
    design, ledger = _load(principal, experiment_id)
    evidence = ledger.cuped_snapshot()
    if evidence is None:
        return CupedUnavailable()
    plan = evidence.plan
    comparison = None
    if evidence.assigned < plan.target_assignments:
        status: Literal["enrolling", "awaiting_outcomes", "insufficient_arm_size", "unavailable_precision", "evaluated"] = "enrolling"
    elif evidence.observed < plan.target_assignments:
        status = "awaiting_outcomes"
    else:
        arms = design.allocations[0][0], design.allocations[1][0]
        first_count = sum(r.arm == arms[0] for r in evidence.rows)
        if min(first_count, len(evidence.rows) - first_count) < 2:
            status = "insufficient_arm_size"
        else:
            try:
                comparison = compute_cuped(plan, evidence.reference_tokens, evidence.rows, arms)
                status = "evaluated"
            except DataValidationError:
                status = "unavailable_precision"
    return CupedResponse(status=status, covariate_name=plan.covariate_name, closed_at=plan.closed_at,
                         target_assignments=plan.target_assignments, confidence=plan.confidence, reference_rows=plan.reference_rows,
                         coefficient=plan.coefficient, center=plan.center, assigned=evidence.assigned, observed=evidence.observed,
                         result=comparison)


@router.post("/{experiment_id}/bayesian", response_model=BayesianResponse)
def compare_arms(experiment_id: ExperimentID, body: BayesianRequest, principal: ReadPrincipal) -> BayesianResponse:
    _, ledger = _load(principal, experiment_id)
    snapshot = ledger.summary_snapshot()
    arms = snapshot.arms
    target = snapshot.cuped_target
    if target is not None and sum(a.observed for a in arms) < target:
        raise HTTPException(status_code=409, detail="The registered CUPED horizon must be complete before comparison.")
    if len(arms) != 2 or any(a.observed == 0 or a.observed != a.assigned for a in arms):
        raise HTTPException(status_code=409, detail="Bayesian comparison requires exactly two arms, both with complete recorded outcomes.")
    first, second = arms
    result = bayesian_ab_test(first.successes, first.observed, second.successes, second.observed,
                              practical_margin=body.practical_margin, credibility=body.credibility)
    return BayesianResponse(first_arm=first.arm, second_arm=second.arm, observed=(first.observed, second.observed),
                            result=result)


@router.get("/{experiment_id}/monitoring", response_model=MonitoringResponse)
def monitor_arm(experiment_id: ExperimentID, principal: ReadPrincipal) -> MonitoringResponse:
    _, ledger = _load(principal, experiment_id)
    prefix = ledger.monitoring_prefix()
    if prefix is None:
        return MonitoringUnavailable()
    plan = prefix.plan
    trials = len(prefix.outcomes)
    if plan.method == "confidence_sequence":
        return ConfidenceSequenceResponse(arm=plan.arm, max_trials=plan.max_trials, prefix_trials=trials,
                                          prefix_state=prefix.state, alpha=plan.alpha,
                                          result=bernoulli_confidence_sequence(sum(prefix.outcomes), trials, alpha=plan.alpha))
    if plan.null_probability is None or plan.alternative_probability is None or plan.beta is None:
        raise ExperimentStorageError("The registered SPRT parameters are incomplete.")
    result = bernoulli_sprt(prefix.outcomes, null_probability=plan.null_probability,
                           alternative_probability=plan.alternative_probability, alpha=plan.alpha, beta=plan.beta)
    return SPRTResponse(arm=plan.arm, max_trials=plan.max_trials, prefix_trials=trials,
                        prefix_state=prefix.state, result=result)

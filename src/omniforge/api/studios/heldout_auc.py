"""Paired AUC inference on one server-produced, provenance-bound holdout."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from scipy.stats import rankdata

from omniforge.api.auth import require_permission
from omniforge.core.exceptions import DataValidationError, MLOpsError
from omniforge.core.performance import compute_df_fingerprint
from omniforge.core.types import Principal
from omniforge.evaluation._inference_inputs import Alternative
from omniforge.evaluation.auc_evidence import NativeAUCEvidence
from omniforge.evaluation.holdout_inference import (
    DeLongResult,
    PairedPermutationResult,
    delong_auc_test,
    paired_permutation_test,
)
from omniforge.mlops.fairness_evidence import holdout_fingerprint
from omniforge.models.base import BaseOmniForgeModel
from omniforge.ui.state import StudySnapshot, study_lock

router = APIRouter(tags=["workbench-s04"])
_PATH = "/s04/heldout-auc"
_EXACT_MAX_UNITS = 10
_MAX_SORT_WORK = 160_000_000
_READER = Annotated[Principal, Depends(require_permission("data:read"))]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class _DeLongPlan(_Request):
    method: Literal["delong"]
    confidence: Annotated[float, Field(strict=True, gt=0, lt=1)]


class _SwapPlan(_Request):
    method: Literal["paired_swap"]
    alternative: Alternative
    draws: Annotated[int, Field(strict=True, ge=100, le=5_000)]
    seed: Annotated[int, Field(strict=True, ge=0, lt=2**32)]


class AUCRequest(_Request):
    evidence_id: UUID
    analysis: Annotated[_DeLongPlan | _SwapPlan, Field(discriminator="method")]
    confirmed_design: StrictBool


class AUCUnavailable(BaseModel):
    status: Literal["unavailable"] = "unavailable"
    reason: str = (
        "No eligible native binary-classification holdout is attached to the current model and study. "
        "Run OmniForge Native AutoML in Studio 06 with an independent random or stratified split."
    )


class AUCScope(BaseModel):
    status: Literal["available"] = "available"
    evidence_id: UUID
    target: str
    first_model: str
    second_model: str
    order: Literal["first_minus_second"] = "first_minus_second"
    positive_class: str
    source: Literal["internal_split", "split_lock"]
    rows: int
    positives: int
    negatives: int


class DeLongResponse(BaseModel):
    method: Literal["delong"] = "delong"
    scope: AUCScope
    result: DeLongResult


class SwapResponse(BaseModel):
    method: Literal["paired_swap"] = "paired_swap"
    scope: AUCScope
    seed: int | None
    result: PairedPermutationResult


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class _BoundHoldout:
    evidence_id: UUID
    capture: NativeAUCEvidence
    champion: BaseOmniForgeModel
    champion_name: str
    target: str
    fingerprint: str
    source_fingerprint: str
    study: StudySnapshot

    def scope(self) -> AUCScope:
        n = len(self.capture.truth)
        positives = int(self.capture.truth.sum())
        return AUCScope(evidence_id=self.evidence_id, target=self.target, first_model=self.champion_name,
                        second_model=self.capture.baseline_name, source=self.capture.source, positive_class=self.capture.positive_class,
                        rows=n, positives=positives, negatives=n - positives)


def _matches_split(capture: NativeAUCEvidence, study: StudySnapshot, target: str) -> bool:
    split = study.split
    if not split or not split.get("active"):
        return capture.source == "internal_split"
    audit = split.get("audit_report")
    return (capture.source == "split_lock" and split.get("target_col") == target
            and split.get("strategy") in {"random", "stratified"}
            and isinstance(audit, dict) and audit.get("passed") is True and audit.get("exact_duplicate_leak_count") == 0)



def _source_cohort_fingerprint(study: StudySnapshot, row_ids: pd.Index, features: pd.Index, target: str) -> str | None:
    """Bind raw source cells separately from the prepared model inputs."""
    source = study.active
    columns = [*features, target]
    if (not source.index.is_unique or not source.columns.is_unique or target in features
            or not set(columns).issubset(study.columns) or not set(columns).issubset(source.columns)):
        return None
    positions = source.index.get_indexer(row_ids)
    if (positions < 0).any():
        return None
    # Select in the scored order, not active-frame display order. The raw
    # values need not equal the prepared input values (e.g. boolean conversion).
    return compute_df_fingerprint(source.iloc[positions, source.columns.get_indexer(columns)])

def bind_native_auc(
    state: dict[str, Any], capture: NativeAUCEvidence | None, *, model: BaseOmniForgeModel, model_name: str,
    target: str, study: StudySnapshot,
) -> None:
    """Bind only the exact row order and holdout fingerprint published for this run; never rescore here."""
    with study_lock(state):
        X, y = state.get("uap_active_X_test"), state.get("uap_active_y_test")
        fingerprint = state.get("uap_active_holdout_fingerprint")
        if (isinstance(capture, NativeAUCEvidence) and isinstance(X, pd.DataFrame) and isinstance(y, pd.Series)
                and capture.row_ids.equals(y.index) and capture.payload_fingerprints == capture.fingerprints(X, np.asarray(y))
                and isinstance(fingerprint, str) and state.get("uap_active_holdout_model") is model
                and state.get("uap_active_model") is model and state.get("uap_active_model_target") == target
                and _matches_split(capture, study, target) and study.is_current(state)):
            source_fingerprint = _source_cohort_fingerprint(study, capture.row_ids, X.columns, target)
            if source_fingerprint is not None:
                # Retain the digest, not a second view of the full study frame.
                state["_uap_native_auc_holdout"] = _BoundHoldout(uuid4(), capture, model, model_name, target, fingerprint,
                                                                source_fingerprint, replace(study, frame=study.active))


def _current_holdout(state: dict[str, Any]) -> _BoundHoldout | None:
    bound = state.get("_uap_native_auc_holdout")
    if (not isinstance(bound, _BoundHoldout) or state.get("uap_active_model") is not bound.champion
            or state.get("uap_active_holdout_model") is not bound.champion or state.get("uap_active_model_target") != bound.target
            or state.get("uap_active_holdout_fingerprint") != bound.fingerprint or not bound.study.is_current(state)
            or not _matches_split(bound.capture, bound.study, bound.target)):
        return None
    X, y = state.get("uap_active_X_test"), state.get("uap_active_y_test")
    if (not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series) or not bound.capture.row_ids.equals(y.index)
            or not {bound.target, *X.columns}.issubset(bound.study.columns)):
        return None
    try:
        if holdout_fingerprint(X, y) != bound.fingerprint:
            return None
        source_fingerprint = _source_cohort_fingerprint(bound.study, bound.capture.row_ids, X.columns, bound.target)
        return bound if source_fingerprint == bound.source_fingerprint else None
    except MLOpsError:
        return None


def _state(principal: Principal, session: str | None) -> dict[str, Any]:
    from omniforge.api import workbench

    return workbench.get_session_state(workbench._sid(session, principal))


def _twice_concordance(truth: NDArray[np.float64], scores: NDArray[np.float64]) -> float:
    # With the same outcomes in every swap, the AUC denominator is constant.
    # Using the integer numerator prevents floating-point subtraction from
    # breaking exact evidence ties when two differences have equal magnitude.
    positive = truth == 1
    n = int(positive.sum())
    return float(2 * rankdata(scores, method="average")[positive].sum() - n * (n + 1))


@router.get(_PATH, response_model=Annotated[AUCScope | AUCUnavailable, Field(discriminator="status")])
def get_auc_scope(principal: _READER, x_session_id: Annotated[str | None, Header()] = "default") -> AUCScope | AUCUnavailable:
    state = _state(principal, x_session_id)
    with study_lock(state):
        bound = _current_holdout(state)
        return bound.scope() if bound else AUCUnavailable()


@router.post(_PATH, response_model=Annotated[DeLongResponse | SwapResponse, Field(discriminator="method")])
def compare_auc(body: AUCRequest, principal: _READER, x_session_id: Annotated[str | None, Header()] = "default") -> DeLongResponse | SwapResponse:
    if not body.confirmed_design:
        raise HTTPException(status_code=422, detail="Confirm the held-out design and test assumptions before running the analysis.")
    state = _state(principal, x_session_id)
    with study_lock(state):
        bound = _current_holdout(state)
        if bound is None or bound.evidence_id != body.evidence_id:
            raise HTTPException(status_code=409, detail="The held-out evidence is unavailable or has changed. Refresh the comparison scope.")
    scope, evidence, plan = bound.scope(), bound.capture, body.analysis
    inputs = evidence.truth, evidence.champion_scores, evidence.baseline_scores
    response: DeLongResponse | SwapResponse
    try:
        if isinstance(plan, _DeLongPlan):
            response = DeLongResponse(scope=scope, result=delong_auc_test(*inputs, confidence=plan.confidence))
        else:
            draws = 2**scope.rows if scope.rows <= _EXACT_MAX_UNITS else plan.draws
            if 2 * draws * scope.rows * math.ceil(math.log2(scope.rows)) > _MAX_SORT_WORK:
                raise DataValidationError("The swap test exceeds the work limit; use fewer draws. No held-out rows were removed.")
            result = paired_permutation_test(*inputs, metric=_twice_concordance, alternative=plan.alternative, draws=plan.draws,
                                             exact_max_units=_EXACT_MAX_UNITS, seed=plan.seed)
            denominator = 2 * scope.positives * scope.negatives
            result = replace(result, first_score=result.first_score / denominator, second_score=result.second_score / denominator,
                             difference=result.difference / denominator)
            response = SwapResponse(scope=scope, seed=None if result.exact else plan.seed, result=result)
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc
    with study_lock(state):
        if _current_holdout(state) is not bound:
            raise HTTPException(status_code=409, detail="The held-out evidence changed while the analysis was running.")
    return response

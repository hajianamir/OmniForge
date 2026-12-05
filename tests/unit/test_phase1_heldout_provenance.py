"""Exercise the Studio 04 evidence publication boundary with separated data views."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from omniforge.api.studios import heldout_auc as studio
from omniforge.core.types import Principal
from omniforge.evaluation.auc_evidence import NativeAUCEvidence
from omniforge.models.baselines import LogisticBaseline
from omniforge.ui.state import StudySnapshot, default_workspace_dict, record_active_holdout, study_lock

CALLER = Principal(subject="provenance-unit", tenant_id="phase1", roles=["viewer"])
FIRST = np.array([0.2, 0.1, 0.7, 0.4, 0.7, 0.3, 0.9, 0.4])
SECOND = np.array([0.2, 0.9, 0.4, 0.2, 0.2, 0.7, 0.4, 0.7])
ROWS = pd.Index([909, 201, 510, 812, 305, 914, 400, 711])
OUTSIDE = [610, 512]


def _prepare(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], pd.DataFrame, NativeAUCEvidence]:
    state = default_workspace_dict()
    active = pd.DataFrame({"predictor": np.arange(10, dtype=float), "note": np.arange(20, 30),
                           "outcome": ["no", "yes", "yes", "no", "yes", "no", "no", "yes", "yes", "no"]},
                          index=ROWS.append(pd.Index(OUTSIDE)))
    # Source display order and prepared/scored order intentionally differ;
    # so do the raw and prepared predictor values.
    active = active.loc[[ROWS[-1], *reversed(OUTSIDE), *reversed(ROWS[:-1])]].copy(deep=True)
    state["uap_df"] = active
    state["uap_active_model"] = LogisticBaseline()
    state["uap_active_model_target"] = "outcome"
    x, y = active.loc[ROWS, ["predictor"]].copy(deep=True), active.loc[ROWS, "outcome"].copy(deep=True)
    x["predictor"] *= 3
    state["uap_active_X_test"], state["uap_active_y_test"] = x, y
    record_active_holdout(state)
    capture = NativeAUCEvidence(ROWS, NativeAUCEvidence.fingerprints(x, y.to_numpy()),
                                y.eq("yes").to_numpy(dtype=float), FIRST, SECOND, "yes", "fixture-baseline", "internal_split")
    monkeypatch.setattr(studio, "_state", lambda _principal, _session: state)
    return state, active, capture


def _bind(state: dict[str, Any], active: pd.DataFrame, evidence: NativeAUCEvidence) -> None:
    with study_lock(state):
        studio.bind_native_auc(state, evidence, model=state["uap_active_model"], model_name="fixture-champion",
                               target="outcome", study=StudySnapshot.capture(state, active))


def _request(scope: studio.AUCScope, **overrides: object) -> studio.AUCRequest:
    return studio.AUCRequest.model_validate({"evidence_id": scope.evidence_id, "confirmed_design": True,
                                            "analysis": {"method": "delong", "confidence": 0.93}, **overrides})


def test_scope_and_analysis_agree_when_raw_and_prepared_values_and_row_orders_differ(monkeypatch: pytest.MonkeyPatch) -> None:
    state, active, evidence = _prepare(monkeypatch)
    _bind(state, active, evidence)
    scope = studio.get_auc_scope(CALLER)
    assert isinstance(scope, studio.AUCScope) and (scope.rows, scope.positives, scope.negatives) == (8, 4, 4)
    # Changing an unused cell or a source row outside the scored cohort does
    # not alter the result. These are in-place edits with stable study identity.
    with study_lock(state):
        active.loc[ROWS[0], "note"] = 99
        active.loc[OUTSIDE[0], "predictor"] = 500
    response = studio.compare_auc(_request(scope), CALLER)
    assert isinstance(response, studio.DeLongResponse)
    assert response.scope == scope
    positive = evidence.truth == 1

    def rank_pairs(scores: np.ndarray) -> float:
        pairs = scores[positive, None] - scores[~positive][None, :]
        return float(((pairs > 0) + 0.5 * (pairs == 0)).mean())

    expected = rank_pairs(FIRST), rank_pairs(SECOND)
    assert (response.result.first_auc, response.result.second_auc, response.result.difference) == pytest.approx((*expected, expected[0]-expected[1]))


@pytest.mark.parametrize("fault", ["source-predictor", "source-label", "prepared-predictor", "prepared-label", "model", "old-id"])
def test_stale_evidence_refuses_to_start_computation(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    state, active, evidence = _prepare(monkeypatch)
    _bind(state, active, evidence)
    before = studio.get_auc_scope(CALLER)
    assert isinstance(before, studio.AUCScope)
    row = ROWS[0]
    request = _request(before)
    with study_lock(state):
        match fault:
            case "source-predictor":
                active.loc[row, "predictor"] = 1000
            case "source-label":
                active.loc[row, "outcome"] = "yes"
            case "prepared-predictor":
                state["uap_active_X_test"].loc[row, "predictor"] = 1000
            case "prepared-label":
                state["uap_active_y_test"].loc[row] = "yes"
            case "model":
                state["uap_active_model"] = LogisticBaseline()
            case "old-id":
                request = _request(before, evidence_id=uuid4())
    if fault != "old-id":
        assert isinstance(studio.get_auc_scope(CALLER), studio.AUCUnavailable)
    calculator = Mock(wraps=studio.delong_auc_test)
    monkeypatch.setattr(studio, "delong_auc_test", calculator)
    with pytest.raises(HTTPException, match="Refresh the comparison scope") as caught:
        studio.compare_auc(request, CALLER)
    assert caught.value.status_code == 409
    calculator.assert_not_called()


@pytest.mark.parametrize("fault", ["raw-edit", "fresh-binding"])
def test_completed_result_is_withheld_if_the_binding_changes_during_calculation(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    state, active, evidence = _prepare(monkeypatch)
    _bind(state, active, evidence)
    old = studio.get_auc_scope(CALLER)
    assert isinstance(old, studio.AUCScope)
    calculate = studio.delong_auc_test

    def finish_then_change(*args: np.ndarray, confidence: float) -> object:
        result = calculate(*args, confidence=confidence)
        with study_lock(state):
            if fault == "raw-edit":
                active.loc[ROWS[1], "outcome"] = "no"
            else:
                record_active_holdout(state)
                _bind(state, active, evidence)
        return result

    monkeypatch.setattr(studio, "delong_auc_test", finish_then_change)
    with pytest.raises(HTTPException, match="changed while the analysis was running") as caught:
        studio.compare_auc(_request(old), CALLER)
    assert caught.value.status_code == 409
    current = studio.get_auc_scope(CALLER)
    if fault == "raw-edit":
        assert isinstance(current, studio.AUCUnavailable)
    else:
        assert isinstance(current, studio.AUCScope) and current.evidence_id != old.evidence_id


@pytest.mark.parametrize("fault", ["missing-row", "duplicate-row", "wrong-prepared-content", "unsupported-split", "overlapping-split", "failed-audit"])
def test_untraceable_or_misaligned_evidence_cannot_be_bound(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    state, active, evidence = _prepare(monkeypatch)
    match fault:
        case "missing-row":
            active = active.drop(index=ROWS[0])
        case "duplicate-row":
            active = pd.concat([active, active.loc[[ROWS[0]]]])
        case "wrong-prepared-content":
            evidence = replace(evidence, payload_fingerprints=("invalid", evidence.payload_fingerprints[1]))
        case "unsupported-split" | "overlapping-split" | "failed-audit":
            state["uap_split_lock"] = {"active": True, "strategy": "group" if fault == "unsupported-split" else "stratified",
                                        "target_col": "outcome", "audit_report": {
                                            "passed": fault != "failed-audit", "exact_duplicate_leak_count": int(fault == "overlapping-split"),
                                        }}
            evidence = replace(evidence, source="split_lock")
    state["uap_df"] = active
    _bind(state, active, evidence)
    assert isinstance(studio.get_auc_scope(CALLER), studio.AUCUnavailable)


@pytest.mark.parametrize("strategy", ["random", "stratified"])
def test_clean_supported_split_keeps_the_result_available(monkeypatch: pytest.MonkeyPatch, strategy: str) -> None:
    state, active, evidence = _prepare(monkeypatch)
    state["uap_split_lock"] = {"active": True, "strategy": strategy, "target_col": "outcome",
                                "audit_report": {"passed": True, "exact_duplicate_leak_count": 0}}
    _bind(state, active, replace(evidence, source="split_lock"))
    scope = studio.get_auc_scope(CALLER)
    assert isinstance(scope, studio.AUCScope) and scope.source == "split_lock"
    assert studio.compare_auc(_request(scope), CALLER).scope == scope

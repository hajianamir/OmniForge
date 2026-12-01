"""Studio 07 outcome, holdout and promotion-evidence regressions."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from omniforge.api import workbench as wb
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.config.settings import get_settings
from omniforge.core.exceptions import EvaluationError, MLOpsError
from omniforge.core.types import Principal
from omniforge.evaluation.fairness import FairnessAuditor
from omniforge.mlops.fairness_evidence import FairnessEvidence
from omniforge.mlops.registry import ModelRegistry
from omniforge.reporting.narrative import NarrativeGenerator
from omniforge.ui.state import load_new_dataset, record_active_holdout


class _UnsupportedLabelClassifier(LogisticRegression):
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predicted = super().predict(X)
        return np.where(predicted == "accept", "alien", predicted)


class _ReorderedPredictionClassifier(LogisticRegression):
    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(super().predict(X), index=X.index).iloc[::-1]


def _workspace(model_type: type[LogisticRegression] = LogisticRegression) -> tuple[dict, dict[str, str]]:
    session = uuid4().hex
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id=get_settings().default_tenant_id)
    state = wb.get_session_state(wb._sid(session, principal))
    study = pd.DataFrame({
        "x": [-2.0, 2.0, -1.0, 1.0] * 4,
        "outcome": ["accept", "reject"] * 8,
        "group": ["A"] * 4 + ["B"] * 4 + ["A"] * 4 + ["B"] * 4,
    })
    load_new_dataset(state, study, "fairness contract", "synthetic fixture", default_target="outcome")
    train, holdout = study.iloc[:8], study.iloc[8:]
    model = model_type().fit(train[["x"]], train["outcome"])
    state.update({
        "uap_active_model": model,
        "uap_active_model_target": "outcome",
        "uap_active_feature_cols": ["x"],
        "uap_active_X_test": holdout[["x"]],
        "uap_active_y_test": holdout["outcome"],
    })
    record_active_holdout(state)
    return state, {"X-API-Key": get_api_key(), "X-Session-ID": session}


@pytest.mark.parametrize("require_fairness_gate", [False, True])
def test_unsupported_predictions_cannot_create_approving_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, require_fairness_gate: bool,
) -> None:
    registry = ModelRegistry(tmp_path / "registry.db", tmp_path / "artifacts", require_fairness_gate=require_fairness_gate)
    monkeypatch.setattr(wb, "_SHARED_REGISTRY", registry)
    state, headers = _workspace(_UnsupportedLabelClassifier)
    with TestClient(create_app(), headers=headers) as client:
        response = client.post("/api/workbench/s07/fairness", json={"sensitive_col": "group"})
        assert response.status_code == 200, response.text
        payload = response.json()
        report = payload["fairness"]
        assert report["assessment_status"] == "insufficient_evidence"
        assert report["passed"] is False
        assert report["invalid_prediction_count"] == 4
        assert report["invalid_label_count"] == report["missing_outcome_count"] == 0
        assert report["assessed_row_count"] == 4
        assert sum(row["count"] for row in report["group_metrics"].values()) == 4
        assert payload["promotion_evidence"] is None
        assert payload["recommended_thresholds"] == {}
        assert "Insufficient evidence" in payload["model_card_markdown"]
        assert "Unsupported Labels / Predictions**: `0 / 4`" in payload["model_card_markdown"]
        assert state["uap_fairness_evidence"]["report"]["passed"] is False

        staged = client.post("/api/workbench/s11/register", json={"model_name": "credit"})
        assert staged.status_code == 200, staged.text
        version = staged.json()["registered"]
        assert version["fairness_passed"] is False
        assert version["fairness_evidence"]["assessment_status"] == "insufficient_evidence"
        assert version["fairness_evidence"]["invalid_prediction_count"] == 4
        assert version["fairness_evidence"]["assessed_row_count"] == 4
        promoted = client.post(
            "/api/workbench/s11/promote",
            json={"model_name": "credit", "version": version["version"], "stage": "Production"},
        )
        assert promoted.status_code == 409, promoted.text


def test_fairness_checks_index_alignment_and_model_bound_holdout() -> None:
    state, headers = _workspace()
    with TestClient(create_app(), headers=headers) as client:
        request = {"sensitive_col": "group"}
        baseline = client.post("/api/workbench/s07/fairness", json=request)
        assert baseline.status_code == 200, baseline.text
        assert baseline.json()["fairness"]["passed"] is True
        assert baseline.json()["promotion_evidence"]["n_holdout_rows"] == 8
        truth = state["uap_active_y_test"]
        state["uap_active_y_test"] = truth.iloc[::-1]
        wrong_order = client.post("/api/workbench/s07/fairness", json=request)
        assert wrong_order.status_code == 400, wrong_order.text
        state["uap_active_y_test"] = pd.Series(truth.to_numpy()[::-1], index=truth.index, name=truth.name)
        wrong_truth = client.post("/api/workbench/s07/fairness", json=request)
        assert wrong_truth.status_code == 200, wrong_truth.text
        assert wrong_truth.json()["cohort"]["model_holdout_verified"] is False
        assert wrong_truth.json()["promotion_evidence"] is None
        assert wrong_truth.json()["fairness"]["assessment_status"] == "insufficient_evidence"
        state["uap_active_y_test"] = truth
        state["uap_active_model"] = _workspace()[0]["uap_active_model"]
        wrong_model = client.post("/api/workbench/s07/fairness", json=request)
        assert wrong_model.status_code == 200, wrong_model.text
        assert wrong_model.json()["promotion_evidence"] is None
        assert wrong_model.json()["fairness"]["assessment_status"] == "insufficient_evidence"


def test_fairness_rejects_misaligned_prediction_index() -> None:
    _, headers = _workspace(_ReorderedPredictionClassifier)
    with TestClient(create_app(), headers=headers) as client:
        response = client.post("/api/workbench/s07/fairness", json={"sensitive_col": "group"})
        assert response.status_code == 400, response.text
        assert "aligned prediction" in response.json()["detail"]


def test_sdk_counts_out_of_support_truth_and_predictions_without_coercion() -> None:
    truth = pd.Series(["accept", "reject", "accept", "alien", "accept", "reject", "accept", "reject"])
    preds = truth.copy()
    preds.iloc[0] = "alien"
    sensitive = pd.Series(["A"] * 4 + ["B"] * 4)
    report = FairnessAuditor().audit(truth, preds, sensitive, classes=["accept", "reject"], positive_label="reject")
    assert report.assessment_status == "insufficient_evidence"
    assert report.invalid_label_count == 1
    assert report.invalid_prediction_count == 2
    assert report.assessed_row_count == 6
    assert report.missing_outcome_count == 0
    with pytest.raises(EvaluationError, match="aligned"):
        FairnessAuditor().audit(truth, preds.iloc[::-1], sensitive, classes=["accept", "reject"], positive_label="reject")

    narrative = NarrativeGenerator().generate_executive_narrative(
        title="Fairness evidence", fairness_report=report.model_dump(), selected_sections=["responsible_ai_governance"],
    )
    section = next(row for row in narrative["sections"] if row["section_id"] == "responsible_ai_governance")
    assert "Insufficient evidence" in section["body"]
    assert any("Unsupported predictions: 2" in bullet for bullet in section["bullets"])


def test_registry_keeps_legacy_evidence_but_requires_current_row_accounting(tmp_path: Path) -> None:
    state, _ = _workspace()
    model, X, y = (state[key] for key in ("uap_active_model", "uap_active_X_test", "uap_active_y_test"))
    protected = state["uap_df"]["group"].reindex(X.index)
    report = FairnessAuditor().audit(y, model.predict(X), protected, classes=model.classes_, positive_label="reject")
    legacy = report.model_copy(update={"assessed_row_count": None})
    evidence = FairnessEvidence.capture(model, X, y, protected, legacy)
    registry = ModelRegistry(tmp_path / "registry.db", tmp_path / "artifacts", require_fairness_gate=True)
    version = registry.register_model(model, "legacy", fairness_evidence=evidence)
    assert version.fairness_evidence is not None
    assert version.fairness_evidence.assessed_row_count is None
    with pytest.raises(MLOpsError, match="requires a current fairness assessment"):
        registry.transition_stage("legacy", version.version, "Production")

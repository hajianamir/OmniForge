"""Studio 07 (Responsible AI, Explainability & Fairness) router."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException
from sklearn.base import is_regressor
from sklearn.metrics import accuracy_score, r2_score

from omniforge.api.auth import require_permission
from omniforge.api.studios.schemas import ExplainReq, FairnessReq
from omniforge.core.exceptions import EvaluationError, MLOpsError
from omniforge.core.types import ModelMetadata, TaskType
from omniforge.core.utils import model_supports_class_probabilities, to_json_object
from omniforge.evaluation.fairness import FairnessAuditor, FairnessReport
from omniforge.evaluation.interpretability import InterpretabilityEngine
from omniforge.evaluation.metrics import (
    is_classification_model,
    validate_class_probabilities,
    validate_model_classes,
    validate_numeric_predictions,
    validate_predicted_labels,
)
from omniforge.evaluation.model_cards import ModelCardGenerator
from omniforge.mlops.fairness_evidence import FairnessEvidence, holdout_fingerprint

router = APIRouter(tags=["workbench-s07"])


def _wb() -> Any:
    from omniforge.api import workbench as wb

    return wb


@router.post("/s07/explain", dependencies=[Depends(require_permission("analysis:execute"))])
def s07_explain(req: ExplainReq, x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    state = _wb().get_session_state(_wb()._sid(x_session_id))
    model = state.get("uap_active_model")
    X_te = state.get("uap_active_X_test")
    y_te = state.get("uap_active_y_test")
    if model is None:
        raise HTTPException(status_code=400, detail="Train a model in Studio 06 first to inspect explanations.")
    if not isinstance(X_te, pd.DataFrame) or X_te.empty or not X_te.columns.is_unique:
        raise HTTPException(status_code=400, detail="Explanations require held-out data. Enable Split Lock and retrain.")
    index = X_te.index
    missing_rows = any((codes == -1).any() for codes in index.codes) if isinstance(index, pd.MultiIndex) else index.hasnans
    if (not isinstance(y_te, pd.Series) or not index.is_unique or not index.equals(y_te.index)
            or missing_rows or y_te.isna().any()):
        raise HTTPException(status_code=400, detail="Explanations require aligned held-out rows and observed labels.")
    fitted_columns = state.get("uap_active_feature_cols")
    if fitted_columns and list(X_te.columns) != list(fitted_columns):
        raise HTTPException(status_code=409, detail="The held-out input columns do not match the fitted model schema.")
    fingerprint = state.get("uap_active_holdout_fingerprint")
    bound_model = state.get("uap_active_holdout_model")
    if (bound_model is not None and bound_model is not model) or (
        fingerprint is not None and fingerprint != holdout_fingerprint(X_te, y_te)
    ):
        raise HTTPException(status_code=409, detail="The saved holdout does not belong to the active model. Retrain before explaining.")
    if not 0 <= req.row_index < len(X_te):
        raise HTTPException(status_code=422, detail="Choose a row inside the held-out dataset.")
    if req.feature_for_pdp is not None and req.feature_for_pdp not in X_te.columns:
        raise HTTPException(status_code=422, detail="Choose a partial-dependence feature from the fitted inputs.")
    pdp_col = req.feature_for_pdp or str(X_te.columns[0])
    classification = is_classification_model(model)
    if not classification and req.class_label is not None:
        raise HTTPException(status_code=422, detail="A class label only applies to a classifier.")

    try:
        classes = validate_model_classes(getattr(model, "classes_", None)) if classification else None

        def predict(features: pd.DataFrame) -> np.ndarray:
            prediction = model.predict(features)
            if classification:
                return validate_predicted_labels(
                    prediction, expected_rows=len(features), classes=classes, expected_index=features.index,
                )
            return validate_numeric_predictions(prediction, expected_rows=len(features), expected_index=features.index)

        validator = (
            validate_predicted_labels(y_te, expected_rows=len(X_te), classes=classes, expected_index=X_te.index)
            if classification
            else validate_numeric_predictions(y_te, expected_rows=len(X_te), expected_index=X_te.index)
        )
        baseline = predict(X_te)
        score_metric = accuracy_score if classification else r2_score

        def score(features: pd.DataFrame, _: pd.Series | np.ndarray) -> float:
            predicted = baseline if features is X_te else predict(features)
            return float(score_metric(validator, predicted))

        selected_class = baseline[req.row_index] if classification else None
        if req.class_label is not None:
            selected_class = validate_predicted_labels([req.class_label], expected_rows=1, classes=classes)[0]
        eng = InterpretabilityEngine(class_label=selected_class)
        importance = eng.permutation_importance(model, X_te, y_te, n_repeats=5, scorer=score) if classification or len(X_te) > 1 else None
    except EvaluationError as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc
    except Exception as exc:
        _wb().logger.warning("explanation_label_scoring_failed", error_type=type(exc).__name__)
        raise HTTPException(status_code=422, detail="The fitted model could not score the held-out rows.") from exc

    local_shap = pdp = explanation_error = None
    try:
        local_shap = eng.explain_shap_local(model, X_te, X_te.iloc[[req.row_index]], n_samples=48)
        pdp = eng.partial_dependence(model, X_te, feature=pdp_col, grid_resolution=15)
    except EvaluationError as exc:
        local_shap = pdp = None
        explanation_error = exc.message
    except Exception as exc:
        local_shap = pdp = None
        _wb().logger.warning("explanation_response_failed", error_type=type(exc).__name__)
        explanation_error = "The fitted model could not evaluate the explanation inputs."

    if (state.get("uap_active_model") is not model or state.get("uap_active_X_test") is not X_te
            or state.get("uap_active_y_test") is not y_te):
        raise HTTPException(status_code=409, detail="The active model or holdout changed while the explanation was running.")
    payload = to_json_object({
        "global_importance": importance,
        "global_importance_metric": "accuracy" if classification else "r2",
        "global_importance_error": "R-squared requires at least two held-out rows." if importance is None else None,
        "local_explanation": local_shap,
        "pdp": pdp,
        "pdp_feature": pdp_col,
        "explanation_error": explanation_error,
        "explanation_response": "class_probability" if classification else "numeric_prediction",
        "explanation_class": selected_class,
        "row_index": req.row_index,
        "heldout_rows": len(X_te),
    })
    state["uap_shap_result"] = {**payload, "holdout_fingerprint": fingerprint}
    _wb().save_studio_result(state, "s07_explain", payload)
    return payload


@router.post("/s07/fairness", dependencies=[Depends(require_permission("mlops:write"))])
def s07_fairness(req: FairnessReq, x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    state = _wb().get_session_state(_wb()._sid(x_session_id))
    full_df = _wb()._require_df(state)
    df = _wb().get_analysis_dataframe(state, full_df)
    model = state.get("uap_active_model")
    X_te = state.get("uap_active_X_test")
    y_te = state.get("uap_active_y_test")
    sens_source = df if req.sensitive_col in df.columns else full_df
    if model is None or req.sensitive_col not in sens_source.columns:
        raise HTTPException(status_code=400, detail="Train a model and select a valid sensitive attribute column.")
    if not isinstance(X_te, pd.DataFrame) or X_te.empty:
        raise HTTPException(status_code=400, detail="Fairness auditing requires held-out data. Enable Split Lock and retrain.")
    if (
        not isinstance(y_te, pd.Series) or y_te.isna().any()
        or not X_te.index.equals(y_te.index) or not X_te.index.is_unique
        or not sens_source.index.is_unique or not X_te.index.isin(sens_source.index).all()
        or (state.get("uap_active_model_target") and y_te.name != state["uap_active_model_target"])
    ):
        raise HTTPException(status_code=400, detail="Fairness auditing requires aligned held-out data with observed labels.")
    raw_sensitive = sens_source[req.sensitive_col].reindex(X_te.index)
    lock = state.get("uap_split_lock") or {}
    cluster_col = req.cluster_col or (lock.get("group_col") if lock.get("active") else None)
    if cluster_col is not None and (cluster_col == req.sensitive_col or cluster_col not in full_df.columns):
        raise HTTPException(status_code=400, detail="Select a valid cluster ID column distinct from the protected column.")
    clusters = full_df[cluster_col].reindex(X_te.index) if cluster_col is not None else None
    prediction = model.predict(X_te)
    preds = np.asarray(prediction, dtype=object)
    if preds.shape != (len(X_te),) or (isinstance(prediction, pd.Series) and not prediction.index.equals(X_te.index)):
        raise HTTPException(status_code=400, detail="Fairness auditing requires one aligned prediction per held-out row.")
    y_arr = y_te.to_numpy()
    task = getattr(model, "task_type", None)
    classes = np.asarray(getattr(model, "classes_", None), dtype=object)
    regression = task == TaskType.REGRESSION or (task is None and is_regressor(model))
    fixed_binary_outcome = (
        not regression and task in (None, TaskType.BINARY_CLASSIFICATION) and classes.shape == (2,)
        and not pd.isna(classes).any() and pd.Index(classes).is_unique
    )
    bound_holdout = (
        model is state.get("uap_active_holdout_model")
        and state.get("uap_active_holdout_fingerprint") == holdout_fingerprint(X_te, y_te)
    )
    auditor = FairnessAuditor()
    positive_label: Any = None
    if regression:
        truth = pd.to_numeric(y_te, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        predicted = np.asarray(pd.to_numeric(preds, errors="coerce"), dtype=float)
        finite_truth = np.isfinite(truth)
        threshold = float(np.median(truth[finite_truth])) if finite_truth.any() else None
        y_bin, p_bin = np.full(len(truth), np.nan), np.full(len(predicted), np.nan)
        if threshold is not None:
            finite_prediction = np.isfinite(predicted)
            y_bin[finite_truth] = truth[finite_truth] >= threshold
            p_bin[finite_prediction] = predicted[finite_prediction] >= threshold
        report = auditor.audit(
            y_bin, p_bin, raw_sensitive, classes=[0, 1], attribute_name=req.sensitive_col, cluster_ids=clusters,
        )
        outcome_definition = {"method": "at_or_above_holdout_median", "threshold": threshold}
    elif fixed_binary_outcome:
        positive_label = classes[-1]
        report = auditor.audit(
            y_te, preds, raw_sensitive, classes=classes, positive_label=positive_label,
            attribute_name=req.sensitive_col, cluster_ids=clusters,
        )
        outcome_definition = {"method": "label_equals", "positive_label": positive_label, "class_order": classes.tolist()}
    else:
        report = auditor.audit(
            y_te, preds, raw_sensitive, classes=[], attribute_name=req.sensitive_col, cluster_ids=clusters,
        )
        outcome_definition = {"method": "unavailable"}
    if not fixed_binary_outcome:
        report = _insufficient_fairness(
            report,
            "Promotion requires two fitted binary classification labels.",
            "Use a fairness policy designed for this model's outcome before requesting promotion.",
        )
    if not bound_holdout:
        report = _insufficient_fairness(
            report,
            "The current model and held-out rows do not match the recorded evaluation.",
            "Retrain the current model and repeat the fairness assessment on its recorded holdout.",
        )
    recommended_thresholds: dict[str, dict[str, float]] = {}
    if (
        fixed_binary_outcome
        and model_supports_class_probabilities(model)
        and hasattr(model, "predict_proba")
        and report.assessment_status != "insufficient_evidence"
    ):
        try:
            proba, class_order, _ = validate_class_probabilities(y_arr, model.predict_proba(X_te), classes=classes)
            positive_index = int(np.flatnonzero(class_order == positive_label)[0])
            positive_proba = proba[:, positive_index]
            recommended_thresholds["demographic_parity"] = FairnessAuditor.optimize_group_thresholds(
                positive_proba, raw_sensitive, criterion="demographic_parity"
            )
            recommended_thresholds["equalized_odds"] = FairnessAuditor.optimize_group_thresholds(
                positive_proba, raw_sensitive, y_true=y_arr, positive_label=positive_label, criterion="equalized_odds"
            )
        except Exception:
            recommended_thresholds = {}
    evidence = None
    if bound_holdout:
        try:
            evidence = FairnessEvidence.capture(model, X_te, y_te, raw_sensitive, report, clusters=clusters)
        except MLOpsError as exc:
            _wb().logger.warning("fairness_binding_unavailable", error_type=type(exc).__name__)
            report = _insufficient_fairness(
                report, "The assessed model could not be bound to its holdout.",
                "Run the fairness assessment again before requesting promotion.",
            )
            recommended_thresholds = {}
    state["uap_fairness_evidence"] = evidence.model_dump(mode="json") if evidence is not None else None
    state["uap_fairness_result"] = report.model_dump()
    meta = getattr(model, "metadata_", None)
    if not isinstance(meta, ModelMetadata):
        meta = ModelMetadata(
            name=str(state.get("uap_active_model_name") or "OmniForge Model"),
            model_family="automl",
            framework="omniforge",
            task_type=TaskType.REGRESSION if regression else TaskType.BINARY_CLASSIFICATION,
        )
    card = ModelCardGenerator.build_model_card(
        meta,
        evaluation_metrics=state.get("uap_active_model_metrics") or {},
        fairness_report=report,
    )
    state["uap_model_card"] = card.to_markdown()
    payload = to_json_object(
        {
            "fairness": report.model_dump(),
            "outcome_definition": outcome_definition,
            "promotion_evidence": {"holdout_fingerprint": evidence.holdout_fingerprint,
                                   "n_holdout_rows": evidence.n_holdout_rows}
            if evidence is not None and report.assessment_status != "insufficient_evidence" else None,
            "cohort": {"holdout_row_count": len(X_te), "model_holdout_verified": bound_holdout},
            "recommended_thresholds": recommended_thresholds,
            "model_card_markdown": card.to_markdown(),
        }
    )
    _wb().save_studio_result(state, "s07_fairness", payload)
    return payload


def _insufficient_fairness(report: FairnessReport, reason: str, recommendation: str) -> FairnessReport:
    return report.model_copy(update={
        "passed": False,
        "assessment_status": "insufficient_evidence",
        "violations": [*report.violations, reason],
        "recommendations": [recommendation],
    })

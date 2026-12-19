"""Studio 11 (MLOps Registry, Experiment Tracking & Drift Monitoring) router."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException

from omniforge.api.auth import authorize_principal, require_permission
from omniforge.api.studios.root_cause import analyze_study_cohorts
from omniforge.api.studios.schemas import DriftReq, PromoteModelReq, RegisterModelReq, RollbackModelReq, RootCauseReq
from omniforge.core.exceptions import MLOpsError
from omniforge.core.types import ModelStage, Principal
from omniforge.core.utils import to_json_object
from omniforge.mlops.drift import DriftDetector
from omniforge.mlops.fairness_evidence import FairnessEvidence, holdout_fingerprint

router = APIRouter(tags=["workbench-s11"])


def _wb() -> Any:
    from omniforge.api import workbench as wb

    return wb


@router.get("/s11/overview", dependencies=[Depends(require_permission("mlops:read"))])
def s11_overview() -> dict[str, Any]:
    reg = _wb().get_tenant_registry()
    trk = _wb().get_tenant_tracker()
    models = [v.model_dump() for v in reg.list_versions()]
    runs = trk.list_runs()
    return to_json_object({"registered_models": models, "experiment_runs": runs})


@router.post("/s11/register")
def s11_register(
    req: RegisterModelReq,
    x_session_id: str | None = Header(default="default"),
    principal: Principal = Depends(require_permission("mlops:write")),
) -> dict[str, Any]:
    stage = _wb().parse_model_stage(req.stage, error_status=400)
    if stage == ModelStage.PRODUCTION:
        authorize_principal(principal, "model:promote")
    state = _wb().get_session_state(_wb()._sid(x_session_id))
    model = state.get("uap_active_model")
    if model is None:
        raise HTTPException(status_code=400, detail="No trained model in active workspace. Run Studio 06 first.")
    reg = _wb().get_tenant_registry()
    evidence = None
    if state.get("uap_fairness_evidence") is not None:
        evidence = FairnessEvidence.model_validate(state["uap_fairness_evidence"])
        X_test, y_test = state.get("uap_active_X_test"), state.get("uap_active_y_test")
        full_df = state.get("uap_df")
        group = evidence.report.protected_attribute
        cluster = evidence.report.cluster_attribute
        if not (
            isinstance(X_test, pd.DataFrame) and isinstance(y_test, pd.Series)
            and not X_test.empty and X_test.index.is_unique and X_test.index.equals(y_test.index)
            and not y_test.isna().any() and model is state.get("uap_active_holdout_model")
            and isinstance(full_df, pd.DataFrame) and group in full_df.columns and full_df.index.is_unique
            and X_test.index.isin(full_df.index).all()
            and (cluster is None or cluster in full_df.columns)
            and holdout_fingerprint(
                X_test, y_test, full_df[group].reindex(X_test.index),
                clusters=full_df[cluster].reindex(X_test.index) if cluster is not None else None,
            ) == evidence.holdout_fingerprint
        ):
            raise HTTPException(status_code=409, detail="The held-out data changed. Run the fairness audit again.")
    report = state.get("uap_fairness_result")
    rejected_unbound_report = (
        report if isinstance(report, dict) and report.get("passed") is False and evidence is None else None
    )
    try:
        ver = reg.register_model(
            model=model,
            model_name=req.model_name,
            metrics={
                k: float(v)
                for k, v in (state.get("uap_active_model_metrics") or {}).items()
                if isinstance(v, (int, float))
            },
            owner=req.owner,
            intended_use=req.intended_use,
            approved_domains=req.approved_domains,
            risk_tier=req.risk_tier,
            fairness_report=rejected_unbound_report,
            fairness_evidence=evidence,
            override_reason=req.override_reason,
            stage=stage,
            principal=principal,
        )
    except MLOpsError as exc:
        if "fairness" in str(exc).lower():
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        raise
    payload = to_json_object(
        {"registered": ver.model_dump(), "registered_models": [v.model_dump() for v in reg.list_versions()]}
    )
    _wb().save_studio_result(state, "s11_registered", payload)
    return payload


@router.post("/s11/promote")
def s11_promote(
    req: PromoteModelReq,
    x_session_id: str | None = Header(default="default"),
    principal: Principal = Depends(require_permission("model:promote")),
) -> dict[str, Any]:
    reg = _wb().get_tenant_registry()
    stage = _wb().parse_model_stage(req.stage, error_status=400)
    try:
        updated = reg.transition_stage(
            req.model_name,
            req.version,
            stage,
            override_reason=req.override_reason,
            principal=principal,
        )
    except MLOpsError as exc:
        if "fairness" in str(exc).lower():
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        raise
    return to_json_object(
        {"updated": updated.model_dump(), "registered_models": [v.model_dump() for v in reg.list_versions()]}
    )


@router.post("/s11/rollback")
def s11_rollback(req: RollbackModelReq, principal: Principal = Depends(require_permission("model:promote"))) -> dict[str, Any]:
    reg = _wb().get_tenant_registry()
    try:
        restored = reg.rollback_production(req.model_name, reason=req.reason, principal=principal)
    except MLOpsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return to_json_object(
        {"restored": restored.model_dump(), "registered_models": [v.model_dump() for v in reg.list_versions()]}
    )


@router.post("/s11/drift", dependencies=[Depends(require_permission("mlops:read"))])
def s11_drift(req: DriftReq, x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    state = _wb().get_session_state(_wb()._sid(x_session_id))
    df = _wb().get_analysis_dataframe(state, _wb()._require_df(state))
    lock = state.get("uap_split_lock") or {}
    controls = [lock.get(k) for k in ("group_col", "time_col", "row_id_col")]
    numeric = df.drop(columns=[c for c in controls if c in df.columns]).select_dtypes(include=[np.number])
    num_df = numeric.replace([np.inf, -np.inf], np.nan).dropna()
    if len(num_df) < 20 or num_df.shape[1] == 0:
        raise HTTPException(status_code=400, detail="Drift detection requires at least 20 numeric rows.")
    cut = max(5, min(len(num_df) - 5, int(len(num_df) * req.split_ratio)))
    report = DriftDetector().detect(num_df.iloc[:cut], num_df.iloc[cut:])
    targets = set(_wb().get_selected_targets(state, df))
    result = report.model_dump()
    for feature in result["features"]:
        feature["study_role"] = "outcome" if feature["column"] in targets else "predictor"
    result["cohorts"] = {
        "method": "retrospective_complete_rows_in_dataset_order",
        "input_rows": len(df), "excluded_nonfinite_rows": len(df) - len(num_df),
        "reference_rows": cut, "current_rows": len(num_df) - cut,
        "predictors": [c for c in numeric.columns if c not in targets],
        "outcomes": [c for c in numeric.columns if c in targets],
    }
    payload = to_json_object({"drift_report": result})
    _wb().save_studio_result(state, "s11_drift", payload)
    return payload


@router.post("/s11/root-cause", dependencies=[Depends(require_permission("mlops:read"))])
def s11_root_cause(
    req: RootCauseReq, x_session_id: str | None = Header(default="default")
) -> dict[str, Any]:
    """C5 causal drift root-cause attribution: drift -> Delta-attribution -> DAG ancestors."""
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    payload = to_json_object(analyze_study_cohorts(state, req))
    _wb().save_studio_result(state, "s11_root_cause", payload)
    return payload

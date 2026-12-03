"""Studio 05 (Feature Engineering & Selection) router."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException

from omniforge.api.auth import authorize_principal, require_permission
from omniforge.api.studios.schemas import FeatureEngReq, FeatureSelReq, wb_cache_and_respond
from omniforge.core.types import Principal
from omniforge.features import FeatureConfig, FeatureEngineeringPipeline, FeatureSelector
from omniforge.features.screening import screen_marginal_features
from omniforge.ui.state import (
    get_engineered_feature_names,
    get_protected_engineered_columns,
    set_engineered_feature_sources,
)

router = APIRouter(tags=["workbench-s05"])


def _wb() -> Any:
    from omniforge.api import workbench as wb
    return wb


@router.post("/s05/engineer")
def s05_engineer_features(
    req: FeatureEngReq,
    x_session_id: str | None = Header(default="default"),
    principal: Principal = Depends(require_permission("data:read")),
) -> dict[str, Any]:
    if req.commit:
        authorize_principal(principal, "data:write")
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    df = _wb()._require_df(state)
    targets = set(_wb().get_selected_targets(state, df))
    study = _wb().get_analysis_dataframe(state, df)
    train_df, _test_df, lock = _wb().get_active_split_frames(state, df)
    controls = {lock.get(key) for key in ("time_col", "group_col", "row_id_col")} if lock is not None else set()
    materialized = set(get_engineered_feature_names(df))
    fit_columns = [c for c in study.columns if c not in targets and c not in controls and c not in materialized]
    mode = req.mode.lower()
    if mode == "complete":
        cfg = FeatureConfig(
            scale_numeric="none",
            correct_skew=True,
            create_interactions=True,
            create_polynomials=True,
            polynomial_degree=max(2, min(req.polynomial_degree, 3)),
            extract_datetime_features=True,
        )
    elif mode == "auto":
        cfg = FeatureConfig(
            scale_numeric="none",
            correct_skew=True,
            create_interactions=True,
            create_polynomials=False,
            polynomial_degree=2,
            extract_datetime_features=True,
        )
    else:
        cfg = FeatureConfig(
            scale_numeric="none",
            correct_skew=req.correct_skew,
            create_interactions=req.add_interactions,
            create_polynomials=req.add_polynomials,
            polynomial_degree=req.polynomial_degree,
            extract_datetime_features=req.add_datetime_features,
        )
    cfg.separate_skew_features = True
    cfg.reserved_feature_names = [name for name in df.columns if name not in materialized]
    fe = FeatureEngineeringPipeline(cfg)
    # Study-wide features can persist through later splits and model CV.
    # Only estimate target-independent transforms at this boundary.
    fe.fit(train_df.loc[:, fit_columns])
    transformed = fe.transform(df.loc[:, fit_columns])
    split_locked = lock is not None
    new_cols = [c for c in transformed.columns if c not in df.columns]
    fitted_sources = fe.derived_feature_sources()
    updated_cols = [
        name for name in fitted_sources if name in materialized and not transformed[name].equals(df[name])
    ]
    issued_cols = [*new_cols, *updated_cols]
    new_sources = {name: fitted_sources[name] for name in issued_cols}
    protected_features = get_protected_engineered_columns(state, df)
    if req.commit and issued_cols:
        merged = df.copy()
        if updated_cols:
            merged[updated_cols] = transformed[updated_cols]
        merged = pd.concat([merged, transformed[new_cols]], axis=1)
        merged.attrs = df.attrs.copy()
        set_engineered_feature_sources(merged, df, new_sources)
        _wb().update_active_dataset(
            state,
            merged,
            stage="Feature Engineering",
            action=f"Engineered {len(new_cols)} new and refreshed {len(updated_cols)} existing features ({mode})",
            details=", ".join(issued_cols[:8]),
            preserve_stage="s05_features",
            row_index_preserved=True,  # concatenation retains the input row labels.
        )
        state["uap_s05_engineered"] = True
    return wb_cache_and_respond(
        state,
        sid,
        "s05_engineer",
        {
            "mode": mode,
            "new_features": new_cols,
            "n_created": len(new_cols),
            "updated_features": updated_cols,
            "split_locked": split_locked,
            "leakage_warning": (
                None if split_locked else
                "Split Lock is not active. These feature statistics use the full dataset and are exploratory."
            ),
            "feature_provenance": {
                "fit_scope": "train_only" if split_locked else "full_frame",
                "fit_rows": len(train_df),
                "split_strategy": lock.get("strategy") if lock is not None else None,
                "target_encoding": "disabled",
                "categorical_encoding": "one_hot_or_frequency",
                "excluded_split_controls": [column for column in df.columns if column in controls],
                "excluded_derived_features": protected_features,
                "sources": new_sources,
                **fe.numeric_feature_parameters(),
            },
        },
    )


@router.post("/s05/select")
def s05_select_features(
    req: FeatureSelReq,
    x_session_id: str | None = Header(default="default"),
    principal: Principal = Depends(require_permission("data:read")),
) -> dict[str, Any]:
    if req.commit:
        authorize_principal(principal, "data:write")
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    full_df = _wb()._require_df(state)
    df = _wb().get_analysis_dataframe(state, full_df)
    targets = _wb().get_selected_targets(state, df)
    target = req.target if (req.target and req.target in df.columns) else (targets[0] if targets else None)
    if not target:
        raise HTTPException(status_code=400, detail="Select a target column before running Feature Selection.")
    train_df, _test_df, lock = _wb().get_active_split_frames(state, full_df)
    if (req.apply_to_run or (req.significant_only and req.commit)) and lock is None:
        raise HTTPException(status_code=400, detail="Lock the training split before applying feature screening to a model or study.")
    train_df = train_df.loc[:, df.columns]
    protected = set(targets) | {target}
    if isinstance(lock, dict) and lock.get("active"):
        protected.update(lock[key] for key in ("time_col", "group_col", "row_id_col") if isinstance(lock.get(key), str))
    dropped_from_inputs = [c for c in protected - {target} if c in train_df.columns]
    try:
        # Keep historical preview/commit behavior; trim constants only for a model run scope.
        X_fit, y_fit, task, preprocessor = _wb()._prepare_xy_fitted(
            train_df.drop(columns=dropped_from_inputs), target, prune_constants=req.apply_to_run and not req.significant_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="The feature selection input schema could not be fitted.") from exc
    task_str = "classification" if task in (_wb().TaskType.BINARY_CLASSIFICATION, _wb().TaskType.MULTICLASS_CLASSIFICATION) else "regression"
    mode = req.mode.lower()
    fit_scope = "train_only" if isinstance(lock, dict) and lock.get("active") else "full_frame"
    screen = None
    sources = preprocessor.feature_sources()
    if req.significant_only:
        screen = screen_marginal_features(
            X_fit, y_fit, sources, classification=task_str == "classification", alpha=req.alpha,
        )
        keep = set(screen.retained)
        X_fit = X_fit.loc[:, [col for col in X_fit if sources[col] in keep]]
        if X_fit.empty:
            state["uap_fs_selected_cols"] = []
            state["uap_fs_scores"] = {}
            return wb_cache_and_respond(state, sid, "s05_select", {
                "mode": mode, "fit_scope": fit_scope, "committed": False,
                "run_scope": None, "run_scope_target": None,
                "selected_features": [], "selected_source_columns": [], "rankings": [],
                "significance_screen": screen.to_dict(),
            })
    methods = ["mutual_info", "f_test", "importance", "l1"] if mode in ("complete", "auto") else [req.method]

    consensus: dict[str, list[float]] = {c: [] for c in X_fit.columns}
    method_breakdown: list[dict[str, Any]] = []
    selected: list[str] = []
    scores: dict[str, float] = {}

    for m_name in methods:
        try:
            selector = FeatureSelector(
                method=cast(Any, m_name), task=cast(Any, task_str), max_features=min(req.top_k, X_fit.shape[1])
            )
            selector.fit(X_fit, y_fit)
            s_dict = dict(selector.scores_)
            perfect = [key for key, value in s_dict.items() if np.isposinf(value)]
            max_v = max((abs(value) for value in s_dict.values() if np.isfinite(value)), default=1.0) or 1.0
            for key, value in s_dict.items():
                if key in consensus:
                    magnitude = abs(value)
                    if perfect:
                        normalized = 1.0 if key in perfect else magnitude / (1.0 + magnitude)
                    else:
                        normalized = magnitude / max_v
                    consensus[key].append(normalized)
            method_breakdown.append({"method": selector.method, "top_5": list(selector.selected_features_)[:5], "perfect_features": perfect})
            if not selected:
                selected = list(selector.selected_features_)
                scores = {k: float(v) for k, v in s_dict.items()}
        except Exception as exc:
            _wb().logger.warning("feature_selection_failed", method=m_name, error_type=type(exc).__name__)
            if len(methods) == 1:
                raise HTTPException(status_code=400, detail="The feature selection method could not evaluate this study.") from exc
            continue

    if not method_breakdown:
        raise HTTPException(
            status_code=400,
            detail="No feature selection method could evaluate this study.",
        )

    if len(methods) > 1:
        scores = {k: round(float(np.mean(vs)), 6) if vs else 0.0 for k, vs in consensus.items()}
        selected = [k for k, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: min(req.top_k, len(scores))]]

    ranked = [
        {
            "feature": key, "score": round(value, 6) if np.isfinite(value) else None,
            "score_status": "perfect_separation" if np.isposinf(value) else "finite",
            "normalized_score": float(np.mean(consensus[key])) if consensus[key] else 0.0,
            "selected": key in selected,
        }
        for key, value in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    ]
    selected_raw = list(dict.fromkeys(sources[feature] for feature in selected))
    if req.commit and selected_raw:
        keep_raw = protected | set(selected_raw) | set(_wb().get_audit_only_columns(state, full_df))
        dropped = [c for c in full_df.columns if c not in keep_raw]
        if dropped:
            _wb().record_exclusion(
                state,
                stage="Studio 05 Feature Selection",
                exclusion_type="Feature Selection Exclusion",
                affected_scope=f"{len(dropped)} unselected columns",
                count=len(dropped),
                total_before=full_df.shape[1],
                criterion_rule=(f"mode={mode}, method={req.method}, top_k={req.top_k}"
                                + (f", train-only Bonferroni screen at alpha={req.alpha}" if screen else "")),
                reason=f"Feature selection kept {len(selected_raw)} source predictors for {len(selected)} ranked features.",
                sample_identifiers=dropped[:10],
            )
            # Only mutate the dataset when columns actually change; a no-op
            # selection should not erase otherwise valid charts or create Undo.
            remaining_cols = [c for c in full_df.columns if c not in set(dropped)]
            updated_df = full_df[remaining_cols].copy()
            _wb().update_active_dataset(
                state,
                updated_df,
                stage="Feature Selection",
                action=f"Dropped {len(dropped)} unselected columns (commit)",
                details=", ".join(dropped[:10]),
                preserve_stage="s05_features",
                row_index_preserved=True,  # selection changes columns, not row labels.
            )
    # Scope/dataset invalidation during a commit clears old selection state.
    state["uap_fs_selected_cols"] = selected
    state["uap_fs_scores"] = scores
    return wb_cache_and_respond(
        state,
        sid,
        "s05_select",
        {
            "mode": mode,
            "method_breakdown": method_breakdown,
            "selected_features": selected,
            "selected_source_columns": selected_raw,
            "fit_scope": fit_scope,
            "significance_screen": screen.to_dict() if screen else None,
            "committed": req.commit,
            "run_scope": {"ignored_columns": [c for c in df.columns if c not in protected and c not in selected_raw]}
            if req.apply_to_run and selected_raw else None,
            "run_scope_target": target if req.apply_to_run and selected_raw else None,
            "rankings": ranked,
        },
    )


# ---------------------------------------------------------------------------
# Studio 06 — Multi-Backend AutoML, Paper-Grade Deep Learning & Future Predictions
# ---------------------------------------------------------------------------

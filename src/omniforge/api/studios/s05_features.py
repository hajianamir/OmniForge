"""Studio 05 (Feature Engineering & Selection) router."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException

from omniforge.api.auth import authorize_principal, require_permission
from omniforge.api.studios.schemas import FeatureEngReq, FeatureSelReq, wb_cache_and_respond
from omniforge.core.exceptions import FeatureEngineeringError
from omniforge.core.types import Principal
from omniforge.features import FeatureConfig, FeatureEngineeringPipeline
from omniforge.features.screening import screen_marginal_features
from omniforge.features.workbench_selection import PreparedSelectionRecipe, rank_workbench_features
from omniforge.ui.state import (
    feature_fit_scopes,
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
    cfg.stable_unranked_interactions = True
    cfg.reserved_feature_names = [name for name in df.columns if name not in materialized]
    fe = FeatureEngineeringPipeline(cfg)
    # Study-wide features can persist through later splits and model CV.
    # Only estimate target-independent transforms at this boundary.
    fe.fit(train_df.loc[:, fit_columns])
    transformed, fitted_outputs = fe.transform_with_fit_dependencies(df.loc[:, fit_columns])
    split_locked = lock is not None
    new_cols = [c for c in transformed.columns if c not in df.columns]
    fitted_sources = fe.derived_feature_sources()
    previous_scopes = feature_fit_scopes(df)
    fit_positions = (
        df.index.get_indexer(train_df.index).tolist() if df.index.is_unique and train_df.index.is_unique else None
    )
    output_scopes: dict[str, list[int] | None] = {}
    for name, parents in fitted_sources.items():
        inherited = [previous_scopes[parent] for parent in parents if parent in previous_scopes]
        dependencies = [*inherited, *([fit_positions] if name in fitted_outputs else [])]
        output_scopes[name] = None if any(scope is None for scope in dependencies) else sorted({
            index for scope in dependencies if scope is not None for index in scope
        })
    updated_cols = [
        name for name in fitted_sources if name in materialized and (
            not transformed[name].equals(df[name]) or previous_scopes.get(name) != output_scopes[name]
        )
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
            new_feature_fit_scopes={name: output_scopes[name] for name in issued_cols},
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
                "fit_dependent_features": [name for name in issued_cols if output_scopes[name] != []],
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
    scope_lock = state.get("uap_split_lock")
    scope_targets = tuple(targets)
    train_df, _test_df, lock = _wb().get_active_split_frames(state, full_df)
    if (req.apply_to_run or (req.significant_only and req.commit)) and lock is None:
        raise HTTPException(status_code=400, detail="Lock the training split before applying feature screening to a model or study.")
    def require_current_recipe_scope() -> None:
        if req.apply_to_run and (
            state.get("uap_df") is not full_df or state.get("uap_split_lock") is not scope_lock
            or tuple(_wb().get_selected_targets(state, full_df)) != scope_targets
            or tuple(_wb().get_analysis_dataframe(state, full_df).columns) != tuple(df.columns)
        ):
            raise HTTPException(status_code=409, detail="The study changed during Studio 05 selection. Prepare the recipe again.")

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
            require_current_recipe_scope()
            state["uap_fs_selected_cols"] = []
            state["uap_fs_scores"] = {}
            return wb_cache_and_respond(state, sid, "s05_select", {
                "mode": mode, "fit_scope": fit_scope, "committed": False,
                "run_scope": None, "run_scope_target": None,
                "selected_features": [], "selected_source_columns": [], "rankings": [],
                "significance_screen": screen.to_dict(),
            })
    try:
        selected, scores, ranked, method_breakdown = rank_workbench_features(
            X_fit, y_fit, task_str=task_str, mode=mode, method=req.method, top_k=req.top_k,
        )
    except FeatureEngineeringError as exc:
        raise HTTPException(status_code=400, detail=exc.message) from exc
    require_current_recipe_scope()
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
            selected_positions = (
                full_df.index.get_indexer(train_df.index[train_df[target].notna()]).tolist()
                if full_df.index.is_unique and train_df.index.is_unique else None
            )
            existing_scopes = feature_fit_scopes(full_df)
            selected_scopes = {
                c: sorted(set(selected_positions) | set(existing_scopes.get(c) or []))
                if selected_positions is not None and (c not in existing_scopes or existing_scopes[c] is not None)
                else None for c in selected_raw
            }
            _wb().update_active_dataset(
                state,
                updated_df,
                stage="Feature Selection",
                action=f"Dropped {len(dropped)} unselected columns (commit)",
                details=", ".join(dropped[:10]),
                preserve_stage="s05_features",
                row_index_preserved=True,  # selection changes columns, not row labels.
                new_feature_fit_scopes=selected_scopes,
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
            "run_scope_id": uuid4().hex if req.apply_to_run and selected_raw else None,
            "fold_recipe": PreparedSelectionRecipe(
                mode=mode, method=req.method, top_k=req.top_k, significant_only=req.significant_only, alpha=req.alpha,
            ).model_dump() if req.apply_to_run and selected_raw else None,
            "run_scope_target": target if req.apply_to_run and selected_raw else None,
            "rankings": ranked,
        },
    )


# ---------------------------------------------------------------------------
# Studio 06 — Multi-Backend AutoML, Paper-Grade Deep Learning & Future Predictions
# ---------------------------------------------------------------------------

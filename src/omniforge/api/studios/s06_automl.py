"""Studio 06 (Multi-Backend AutoML, Non-Parametric Analytical & Deep Learning) router."""

from __future__ import annotations

import io
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from sklearn.model_selection import train_test_split

from omniforge.api.auth import require_permission
from omniforge.api.jobs import JobCancellationToken, JobQueueFullError
from omniforge.api.studios.heldout_auc import bind_native_auc
from omniforge.api.studios.schemas import (
    AutoMLRunReq,
    DeepBenchReq,
    NonParametricRunReq,
    SinglePredictReq,
    wb_cache_and_respond,
)
from omniforge.automl.backends import AutoMLBackendHub, probe_automl_backends
from omniforge.core.exceptions import DataValidationError, EvaluationError, FeatureEngineeringError
from omniforge.core.types import TaskType
from omniforge.core.utils import model_supports_class_probabilities, to_json_object
from omniforge.data.splitting import LeakageSafeSplitter, SplitConfig, SplitStrategyType
from omniforge.evaluation.equations import ModelEquationExtractor, portable_formula_warning
from omniforge.evaluation.metrics import (
    is_classification_model,
    validate_model_probabilities,
    validate_numeric_predictions,
    validate_predicted_labels,
)
from omniforge.features.inference import WorkbenchInputPreprocessor
from omniforge.features.workbench_selection import PreparedSelectionFoldTransform, PreparedSelectionRecipe
from omniforge.models.baselines import BaselineBenchmarkSuite, BaselineEvidence, baseline_feature_evidence
from omniforge.models.deep import (
    CNN1DModel,
    FTTransformerModel,
    GraphNeuralNetworkModel,
    MLPModel,
    ResNetTabularModel,
    TabNetModel,
)
from omniforge.models.nonparametric import NonParametricAnalyticalSuite
from omniforge.ui.state import (
    StudySnapshot,
    clear_supervisory_evaluation,
    get_studio_results,
    record_active_holdout,
    study_lock,
    verify_model_fit_scope,
)

router = APIRouter(tags=["workbench-s06"])


def _wb() -> Any:
    from omniforge.api import workbench as wb
    return wb


def _prepare_holdout(
    frame: pd.DataFrame | None, target: str, preprocessor: WorkbenchInputPreprocessor
) -> tuple[pd.DataFrame, pd.Series] | None:
    if frame is None:
        return None
    observed = frame.dropna(subset=[target])
    if observed.empty:
        raise HTTPException(status_code=400, detail=f"The locked test partition has no observed values for '{target}'.")
    return preprocessor.transform(observed.drop(columns=[target])), observed[target]


def _modeling_scope(
    frame: pd.DataFrame, targets: list[str], requested: str | None, ignored: list[str],
) -> tuple[str, list[str]]:
    if requested is None and len(targets) != 1:
        raise HTTPException(status_code=400, detail="Select exactly one target for this run.")
    target = requested if requested is not None else targets[0]
    if target not in frame.columns:
        raise HTTPException(status_code=400, detail="The requested target is outside the active study columns.")
    outcomes = set(targets) - {target}
    if (set(ignored) & (outcomes | {target})) or set(ignored) - set(frame.columns):
        raise HTTPException(status_code=400, detail="Ignored columns must exist in the study and cannot include outcomes.")
    columns = [col for col in frame.columns if col not in outcomes and col not in ignored]
    if len(columns) < 2:
        raise HTTPException(status_code=400, detail="No predictor columns remain after excluding selected outcomes.")
    return target, columns


def _prepared_selection_scope(state: dict[str, Any], target: str) -> dict[str, Any] | None:
    prepared = get_studio_results(state).get("s05_select")
    if not isinstance(prepared, dict) or prepared.get("run_scope_target") != target:
        return None
    scope = prepared.get("run_scope")
    return {**scope, "id": prepared.get("run_scope_id"), "fold_recipe": prepared.get("fold_recipe")} if isinstance(scope, dict) else None


def _reject_precomputed_selection(scope: dict[str, Any] | None, ignored: list[str]) -> None:
    """Catch the legacy Studio 05 handoff, including partial reuse or additional manual exclusions."""
    preselected = set(scope.get("ignored_columns") or ()) if scope is not None else set()
    if preselected.intersection(ignored):
        raise HTTPException(
            status_code=400,
            detail="Studio 05 exclusions were fitted on the outer training rows. Use the Multi-Layer Stacker's "
                   "fold-local Studio 05 recipe, or run without these prepared exclusions.",
        )


@router.get("/s06/backends", dependencies=[Depends(require_permission("model:read"))])
def s06_list_backends() -> dict[str, Any]:
    return to_json_object({"automl_backends": probe_automl_backends()})


@router.post("/s06/automl", dependencies=[Depends(require_permission("model:train"))])
def s06_run_automl(req: AutoMLRunReq, x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    with study_lock(state):
        active_df = _wb()._require_df(state)
        study = StudySnapshot.capture(state, active_df)
        df, targets = study.frame, list(study.targets)
        target, columns = _modeling_scope(df, targets, req.target, req.ignored_columns)
        prepared = _prepared_selection_scope(state, target)
        _reject_precomputed_selection(prepared, req.ignored_columns)
        recipe = None
        if req.prepared_selection_id is not None:
            if (
                not prepared or prepared.get("id") != req.prepared_selection_id
                or not isinstance(prepared.get("fold_recipe"), dict) or not state.get("uap_split_lock")
            ):
                raise HTTPException(status_code=409, detail="Prepare a new Studio 05 scope for this target and Split Lock.")
            if req.backend.strip().lower() != "multi_layer_stacker":
                raise HTTPException(status_code=400, detail="Only the Multi-Layer Stacker can refit a Studio 05 recipe inside every fold.")
            recipe = PreparedSelectionRecipe.model_validate(prepared["fold_recipe"])
        train_df, test_df, lock = _wb().get_active_split_frames(state, active_df)
    if lock:
        controls = {lock.get(key) for key in ("row_id_col", "group_col", "time_col")}
        if target in controls:
            raise HTTPException(status_code=400, detail="The outcome cannot also control the Split Lock.")
        columns = [column for column in columns if column not in controls]
    if len(columns) < 2:
        raise HTTPException(status_code=400, detail="No predictors remain after removing Split Lock control columns.")
    verify_model_fit_scope(active_df, columns, None, nested=True)
    automl_source = train_df.loc[:, columns]
    if int(automl_source[target].notna().sum()) < 10:
        raise HTTPException(status_code=400, detail="The training partition needs at least 10 observed target values.")
    holdout_source = test_df.loc[:, columns] if test_df is not None else None
    backend_id = req.backend.strip().lower()
    native_backend = backend_id == "omniforge_native"
    strategy = lock.get("strategy", "auto") if lock else None
    if strategy in {"group", "time_series"} and backend_id not in {"omniforge_native", "multi_layer_stacker"}:
        raise HTTPException(
            status_code=400,
            detail="This backend cannot honor the active Split Lock. Select OmniForge Native or the Multi-Layer Stacker.",
        )

    def split_options(target_name: str) -> dict[str, Any]:
        if not lock:
            return {}
        rows = train_df.loc[train_df[target_name].notna()]
        options: dict[str, Any] = {"split_strategy": strategy}
        if strategy == "group":
            options["groups"] = rows[lock["group_col"]].to_numpy()
        elif strategy == "time_series":
            time_col = lock.get("time_col")
            if time_col:
                options["time_values"] = rows[time_col].to_numpy()
            options["gap"] = lock.get("gap", 0)
        return options

    def sources_for(target_name: str) -> tuple[pd.DataFrame, pd.DataFrame | None, str | None]:
        if native_backend or holdout_source is not None:
            return automl_source, holdout_source, strategy
        observed = automl_source.dropna(subset=[target_name])
        if len(observed) < 13:
            return observed, None, None  # Preserve the minimum 10 development rows needed by the adapter.
        reserved = LeakageSafeSplitter(SplitConfig(test_size=0.2)).split(observed, target_col=target_name)
        return observed.iloc[reserved.train_indices], observed.iloc[reserved.test_indices], reserved.strategy_used

    def _execute(*, cancellation_token: JobCancellationToken | None = None) -> dict[str, Any]:
        if cancellation_token is not None:
            cancellation_token.checkpoint()
        fit_source, test_source, holdout_strategy = sources_for(target)
        X, y, task, input_preprocessor = _wb()._prepare_xy_fitted(fit_source, target, raw_features=True)
        holdout = _prepare_holdout(test_source, target, input_preprocessor)
        work_df = X.copy()
        work_df[target] = y.to_numpy()
        fold_options = split_options(target)
        if recipe is not None:
            fold_options["fold_transform_factory"] = partial(
                PreparedSelectionFoldTransform, recipe=recipe, classification=task != TaskType.REGRESSION,
            )
        res = AutoMLBackendHub.run(
            work_df,
            target_col=target,
            backend=req.backend,
            task_type=task,
            time_budget_seconds=req.time_budget_seconds,
            cv_folds=req.cv_folds,
            max_carbon_grams_co2e=req.max_carbon_grams_co2e,
            max_inference_latency_ms=req.max_inference_latency_ms,
            holdout=holdout,
            holdout_strategy=holdout_strategy,
            strict_native_duplicates=holdout is None,
            capture_auc_evidence=native_backend,
            **fold_options,
        )
        if cancellation_token is not None:
            cancellation_token.checkpoint()
        eq_dict: dict[str, Any] = {}
        try:
            eq_rep = ModelEquationExtractor.extract(
                res.best_model,
                feature_names=list(X.columns),
                target_name=target,
                X_reference=X.iloc[: min(len(X), 500)],
            )
            eq_dict = eq_rep.model_dump() if hasattr(eq_rep, "model_dump") else dict(eq_rep)
        except Exception as exc:
            _wb().logger.debug("equation_extract_skipped", error_type=type(exc).__name__)

        regression = task == _wb().TaskType.REGRESSION
        evaluation = res.extra.get("evaluation") or {}
        if recipe is not None:
            evaluation["feature_selection_fit_scope"] = "each_training_fold"
            evaluation["prepared_selection_id"] = req.prepared_selection_id
        if lock:
            evaluation.update({
                "split_lock_strategy": strategy,
                "split_lock_audit": lock.get("audit_report"),
                "split_lock_gap": lock.get("gap", 0) if strategy == "time_series" else None,
            })
        partition = evaluation.get("best_score_partition", "test")
        baseline_score = evaluation.get(f"{partition}_baseline_score")
        lift = res.lift_over_best_baseline
        lift_label = f"{lift:+.4f}" if lift is not None else "unavailable"
        comparison = evaluation.get("lift_comparison") or {"status": "unavailable"}
        ranked_lb = []
        for idx_lb, row_lb in enumerate(res.leaderboard or [], start=1):
            r_copy = dict(row_lb)
            name = r_copy.get("model") or r_copy.get("model_name")
            raw_score = r_copy.get(res.primary_metric, r_copy.get("cv_score", r_copy.get("score")))
            r_copy["rank"] = idx_lb
            if name == res.best_model_name:
                r_copy["acceptance_status"] = "ACCEPTED (CHAMPION)" if comparison.get("supports_improvement") else "SELECTED — IMPROVEMENT NOT ESTABLISHED"
                r_copy["lift_comparison"] = comparison
            else:
                r_copy["acceptance_status"] = "BENCHMARKED"
            if evaluation.get("leaderboard_partition") == "validation" and raw_score is not None:
                r_score = float(raw_score)
                validation_baseline = evaluation.get("validation_baseline_score")
                r_copy["selection_criterion"] = f"Validation {res.primary_metric} ({'lower' if regression else 'higher'} is better)"
                if validation_baseline is not None:
                    r_lift = validation_baseline - r_score if regression else r_score - validation_baseline
                    r_copy["lift_over_baseline"] = round(r_lift, 4)
                r_copy["rationale"] = f"Validation {res.primary_metric}={r_score:.4f}."
            ranked_lb.append(r_copy)

        with study_lock(state):
            if not study.is_current(state):
                raise HTTPException(status_code=409, detail="The workspace changed during training. Start a new AutoML run.")

            # Once model publication begins, cancellation is no longer accepted.
            if cancellation_token is not None:
                cancellation_token.begin_commit()
            state["uap_active_model"] = res.best_model
            state["uap_active_model_target"] = target
            state["uap_active_model_name"] = f"{res.best_model_name} ({res.executed_backend})"
            state["uap_active_model_metrics"] = {
                res.primary_metric: res.best_score,
                "baseline_score": baseline_score,
                "lift_over_baseline": res.lift_over_best_baseline,
            }
            active_columns = evaluation.get("input_columns", list(X.columns))
            input_preprocessor.fit(fit_source.loc[:, active_columns])  # Raw normalization only; no statistics are estimated.
            state["uap_active_feature_cols"] = active_columns
            state["uap_active_input_preprocessor"] = input_preprocessor
            evaluation_indices = getattr(res, "evaluation_indices", None)
            if holdout is not None:
                state["uap_active_X_test"], state["uap_active_y_test"] = holdout[0].loc[:, active_columns], holdout[1]
            elif evaluation_indices is not None and evaluation.get("best_score_partition") == "test":
                state["uap_active_X_test"] = X.loc[:, active_columns].iloc[evaluation_indices]
                state["uap_active_y_test"] = y.iloc[evaluation_indices]
            else:
                state["uap_active_X_test"] = None
                state["uap_active_y_test"] = None
            record_active_holdout(state)
            capture = getattr(res, "auc_holdout", None)
            if capture is not None:
                # The saved tournament result must never serialize row-level AUC
                # evidence into a workspace archive. Keep it only in the runtime binding.
                res.auc_holdout = None
                if native_backend and res.executed_backend == "omniforge_native":
                    bind_native_auc(state, capture, model=res.best_model, model_name=res.best_model_name, target=target, study=study)
            state["uap_automl"] = res
            state["uap_active_model_equation"] = eq_dict
            state["uap_model_equations"] = {target: {res.best_model_name: eq_dict}} if eq_dict else {}
            _wb().record_lineage(
                state,
                "AutoML",
                f"Trained {res.executed_backend} ({res.best_model_name})",
                f"{res.primary_metric}={res.best_score:.4f} (Lift {lift_label})",
            )
            return wb_cache_and_respond(
                state,
                sid,
                "s06_automl",
                {
                    "target": target,
                    "backend_requested": res.requested_backend,
                    "backend_used": res.executed_backend,
                    "fallback_reason": res.fallback_reason,
                    "task_type": res.task_type.value,
                    "primary_metric": res.primary_metric,
                    "best_model_name": res.best_model_name,
                    "best_score": res.best_score,
                    "baseline_score": baseline_score,
                    "baseline_name": evaluation.get(f"{partition}_baseline_name"),
                    "baseline_comparison_status": "available" if lift is not None else "unavailable",
                    "lift_comparison": comparison,
                    "lift_over_baseline": res.lift_over_best_baseline,
                    "elapsed_seconds": res.elapsed_seconds,
                    "leaderboard": ranked_lb,
                    "equation": eq_dict,
                    "metadata": res.extra,
                },
            )

    if req.async_job:
        owner = _wb().current_job_owner_key() or "default"
        try:
            rec = _wb().job_manager.submit(f"AutoML ({req.backend})", _execute, owner_key=owner, cancellable=True)
        except JobQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "5"}) from exc
        return {"job": rec.to_dict()}
    return _execute()


@router.get("/s06/export-formula", dependencies=[Depends(require_permission("model:read"))])
def s06_export_external_formula(
    model_id: str | None = None,
    x_session_id: str | None = Header(default="default"),
) -> StreamingResponse:
    """Download a self-contained zero-dependency Python deployment file (.py) containing
    the exact standalone prediction function plus Excel, SQL, C/MATLAB, and LaTeX formulas."""
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    eq: dict[str, Any] | None = None

    if model_id:
        catalog = _wb().SupervisoryPredictionMonitor.catalog_available_models(state)
        entry = next((m for m in catalog if m["model_id"] == model_id), None)
        ref_df = state.get("uap_df") if isinstance(state.get("uap_df"), pd.DataFrame) else None
        eq = _wb().SupervisoryPredictionMonitor.extract_model_equation(entry, ref_df=ref_df)
    if not eq:
        eq = state.get("uap_active_model_equation")
    if not eq and state.get("uap_active_model") is not None:
        catalog = _wb().SupervisoryPredictionMonitor.catalog_available_models(state)
        ref_df = state.get("uap_df") if isinstance(state.get("uap_df"), pd.DataFrame) else None
        eq = _wb().SupervisoryPredictionMonitor.extract_model_equation(catalog[0] if catalog else None, ref_df=ref_df)
    if not eq:
        raise HTTPException(status_code=400, detail="No trained model equation available to export yet. Run Studio 03, Studio 06, or Studio 14 first.")

    model_name = str(eq.get("model_name") or "omniforge_model")
    target_name = str(eq.get("target_name") or "target")
    py_code = str(eq.get("formula_python") or "")
    excel_code = str(eq.get("formula_excel") or "")
    sql_code = str(eq.get("formula_sql") or "")
    cm_code = str(eq.get("formula_c_matlab") or "")
    latex_code = str(eq.get("formula_latex") or "")
    plain_eq = str(eq.get("surrogate_plain_equation") or eq.get("formula_plain") or "")
    summary = str(eq.get("external_usage_summary") or "")
    r2_val = eq.get("surrogate_fidelity_r2")
    rules = str(eq.get("decision_rules_text") or "")
    warning = portable_formula_warning(str(eq.get("equation_type") or ""), r2_val, eq.get("surrogate_validation") or {})

    script_parts = [
        "OmniForge — Standalone External Deployment Equation & Scoring Module",
        f"Model:  {model_name}",
        f"Target: {target_name}",
        f"Type:   {eq.get('equation_type', 'analytical')}",
        f"Summary: {summary}",
        f"Reference-Fitted Surrogate R^2: {r2_val if r2_val is not None else 'Unavailable'}",
        "",
        "Plain Analytical Relationship:",
        f"  {plain_eq}",
        "",
        "LaTeX Relationship:",
        f"  {latex_code}",
        "",
        "Microsoft Excel Formula:",
        f"  {excel_code}",
        "",
        "ANSI SQL Expression:",
        "\n".join(f"  {ln}" for ln in sql_code.splitlines()),
        "",
        "MATLAB / C / PLC Structured-Text Formula:",
        "\n".join(f"  {ln}" for ln in cm_code.splitlines()),
    ]
    if warning:
        script_parts.insert(1, warning)
        script_parts[0] = "OmniForge — Standalone Analytical Approximation"
    if rules:
        script_parts.extend(["", "Representative Decision Tree Rules:", rules])
    if not py_code.strip():
        raise HTTPException(status_code=400, detail="No executable Python equation is available for this model.")
    script = "\n\n".join((repr("\n".join(script_parts)), py_code))
    try:
        compile(script, "<equation export>", "exec")
    except (SyntaxError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="The saved equation cannot be exported as valid Python. Regenerate the equation.") from exc
    payload_bytes = script.encode("utf-8")
    safe_fname = "".join(ch if (ch.isascii() and ch.isalnum()) or ch in "_-" else "_" for ch in f"omniforge_{target_name}_{model_name}")[:60]
    purpose = "inspection" if warning else "external"
    return StreamingResponse(
        io.BytesIO(payload_bytes),
        media_type="text/x-python",
        headers={"Content-Disposition": f'attachment; filename="{safe_fname}_{purpose}.py"'},
    )


@router.post("/s06/nonparametric", dependencies=[Depends(require_permission("model:train"))])
def s06_run_nonparametric_analytical(
    req: NonParametricRunReq, x_session_id: str | None = Header(default="default")
) -> dict[str, Any]:
    """Benchmark analytical candidates; do not promote a champion without a scored reference."""
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    with study_lock(state):
        active_df = _wb()._require_df(state)
        study = StudySnapshot.capture(state, active_df)
        df, targets = study.frame, list(study.targets)
        target, columns = _modeling_scope(df, targets, req.target, req.ignored_columns)
        _reject_precomputed_selection(_prepared_selection_scope(state, target), req.ignored_columns)
        train_df, test_df, lock = _wb().get_active_split_frames(state, active_df)
    if lock:
        controls = {lock.get(key) for key in ("row_id_col", "group_col", "time_col")}
        columns = [column for column in columns if column == target or column not in controls]
    verify_model_fit_scope(active_df, columns, None, nested=True)
    observed = train_df.loc[train_df[target].notna()]
    X, y = observed.loc[:, [column for column in columns if column != target]], observed[target]
    if len(X) < 12 or X.shape[1] < 1:
        raise HTTPException(status_code=400, detail="Non-parametric analytical modeling requires at least 12 rows and 1 predictor.")
    holdout = test_df.loc[test_df[target].notna()] if test_df is not None else None
    if holdout is not None and holdout.empty:
        raise HTTPException(status_code=400, detail="The locked test partition has no observed outcome values.")
    design: SplitStrategyType = lock["strategy"] if lock else "auto"
    group_col = lock.get("group_col") if lock and design == "group" else None
    time_col = lock.get("time_col") if lock and design == "time_series" else None
    try:
        res = NonParametricAnalyticalSuite.run(
            X,
            y,
            task_type=_wb()._infer_task(y),
            target_name=target,
            cv_folds=req.cv_folds,
            models=req.models,
            n_knots=req.n_knots,
            spline_degree=req.spline_degree,
            bandwidth=req.bandwidth,
            n_neighbors=req.n_neighbors,
            rbf_gamma=req.rbf_gamma,
            X_test=holdout.loc[:, X.columns] if holdout is not None else None,
            y_test=holdout[target] if holdout is not None else None,
            split_strategy=design,
            groups=observed[group_col].to_numpy() if group_col is not None else None,
            time_values=observed[time_col].to_numpy() if time_col is not None else None,
            gap=int(lock.get("gap", 0)) if lock and design == "time_series" else 0,
            prepare_workbench_inputs=True,
        )
    except (EvaluationError, FeatureEngineeringError) as exc:
        raise HTTPException(status_code=400, detail=exc.message) from exc
    fitted_map = res.pop("_fitted_models", {})
    input_preprocessor = res.pop("_input_preprocessor")
    prepared_holdout = res.pop("_prepared_holdout")
    feat_cols = input_preprocessor.output_columns
    for row in res.get("leaderboard", []):
        row["n_features"] = len(feat_cols)

    with study_lock(state):
        if not study.is_current(state):
            raise HTTPException(status_code=409, detail="The study changed during non-parametric training. Run again on the current scope.")
        clear_supervisory_evaluation(state)
        np_store = state.setdefault("uap_nonparametric_models", {})
        tgt_map: dict[str, Any] = {}
        lb_lookup = {r["model_name"]: r for r in (res.get("leaderboard") or [])}
        for m_name, m_obj in fitted_map.items():
            if m_name.startswith("Parametric_"):
                continue
            row_m = lb_lookup.get(m_name, {})
            tgt_map[m_name] = {
                "model": m_obj,
                "feature_cols": feat_cols,
                "input_preprocessor": input_preprocessor,
                "metrics": {
                    str(row_m.get("primary_metric", "score")): row_m.get("primary_score"),
                    "lift_vs_parametric": row_m.get("lift_vs_parametric"),
                    "holdout_score": row_m.get("holdout_primary_score"),
                },
            }
        np_store[target] = tgt_map

        # Promote champion non-parametric model as active if no champion model exists yet
        champ_name = str(res.get("champion_model") or "")
        champ_obj = fitted_map.get(champ_name)
        champion_score = res.get("champion_score")
        reference_score = res.get("parametric_reference_score")
        comparable = res.get("comparison_status") == "available" and reference_score is not None
        if comparable and champ_obj is not None and champion_score is not None and state.get("uap_active_model") is None:
            state["uap_active_model"] = champ_obj
            state["uap_active_model_target"] = target
            state["uap_active_model_name"] = champ_name
            state["uap_active_model_metrics"] = {
                "score": champion_score,
                "parametric_reference": reference_score,
                "holdout_score": lb_lookup[champ_name].get("holdout_primary_score"),
            }
            state["uap_active_feature_cols"] = feat_cols
            state["uap_active_input_preprocessor"] = input_preprocessor
            if holdout is not None and prepared_holdout is not None and "holdout_primary_score" in lb_lookup[champ_name]:
                state["uap_active_X_test"], state["uap_active_y_test"] = prepared_holdout, holdout[target]
            else:
                state["uap_active_X_test"], state["uap_active_y_test"] = None, None
            record_active_holdout(state)

        _wb().record_lineage(
            state,
            "Non-Parametric Modeling",
            (
                f"Evaluated {len(tgt_map)} Non-Parametric Analytical Models vs. Parametric Linear"
                if comparable
                else f"Non-parametric candidates scored: {len(tgt_map)}"
            ),
            f"Champion={champ_name} ({champion_score:.4f})" if comparable and champion_score is not None else res["verdict"],
        )
        return wb_cache_and_respond(state, sid, "s06_nonparametric", dict(res))


@router.post("/s06/deep-learning", dependencies=[Depends(require_permission("model:train"))])
def s06_run_deep_benchmark(req: DeepBenchReq, x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    """Benchmark Paper-Grade Deep Learning Architectures (FT-Transformer, TabNet, ResNet-Tabular, MLP, 1D-CNN, GNN) vs. Baselines."""
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    with study_lock(state):
        active_df = _wb()._require_df(state)
        study = StudySnapshot.capture(state, active_df)
        df, targets = study.frame, list(study.targets)
        target, columns = _modeling_scope(df, targets, req.target, req.ignored_columns)
        _reject_precomputed_selection(_prepared_selection_scope(state, target), req.ignored_columns)
        train, test, lock = _wb().get_active_split_frames(state, active_df)
    if lock:
        keys = {lock.get(key) for key in ("time_col", "group_col", "row_id_col")}
        columns = [col for col in columns if col not in keys or col == target]
    if len(columns) < 2:
        raise HTTPException(status_code=400, detail="No predictors remain after removing Split Lock control columns.")
    train = train.dropna(subset=[target])
    split_strategy: str | None
    if test is None:
        if len(train) < 12:
            raise HTTPException(status_code=400, detail="The deep benchmark needs at least 12 observed rows for a holdout.")
        test_rows = min(len(train) - 10, max(2, len(train) // 5))
        task = _wb()._infer_task(train[target])
        counts = train[target].value_counts()
        can_stratify = task != _wb().TaskType.REGRESSION and counts.min() >= 2 and len(counts) <= test_rows
        train, test = train_test_split(
            train, test_size=test_rows, random_state=42, stratify=train[target] if can_stratify else None,
        )
        split_source = "benchmark_holdout"
        split_strategy = "stratified" if can_stratify else "random"
    else:
        test = test.loc[:, columns].dropna(subset=[target])
        split_source = "split_lock"
        split_strategy = lock.get("strategy") if lock else None
    if len(train) < 10 or len(test) < 2:
        raise HTTPException(status_code=400, detail="The deep benchmark needs 10 observed training rows and 2 held-out rows.")

    training_rows, heldout_rows = len(train), len(test)
    task = _wb()._infer_task(train[target])
    is_clf = task in (_wb().TaskType.BINARY_CLASSIFICATION, _wb().TaskType.MULTICLASS_CLASSIFICATION)
    def class_counts(frame: pd.DataFrame) -> dict[str, int] | None:
        return {str(label): int(count) for label, count in frame[target].value_counts().items()} if is_clf else None

    available_holdout_counts = class_counts(test)
    holdout_sampling = "all_rows"
    if training_rows + heldout_rows > req.max_rows:
        train_limit = min(training_rows, max(10, min(req.max_rows - 2, req.max_rows * training_rows // (training_rows + heldout_rows))))
        test_limit = min(heldout_rows, req.max_rows - train_limit)
        if train_limit < training_rows:
            positions = np.arange(training_rows)
            counts = train[target].value_counts()
            stratify = train[target] if is_clf and counts.min() >= 2 and len(counts) <= min(train_limit, training_rows - train_limit) else None
            kept, _ = train_test_split(positions, train_size=train_limit, random_state=42, stratify=stratify)
            train = train.iloc[np.sort(kept)]
        if test_limit < heldout_rows:
            counts = test[target].value_counts()
            can_stratify = is_clf and counts.min() >= 2 and len(counts) <= min(test_limit, heldout_rows - test_limit)
            kept, _ = train_test_split(
                np.arange(heldout_rows), train_size=test_limit, random_state=42,
                stratify=test[target] if can_stratify else None,
            )
            holdout_sampling = "stratified_without_replacement" if can_stratify else "random_without_replacement"
            test = test.iloc[np.sort(kept)]
    if is_clf and (train[target].nunique() < 2 or not test[target].isin(train[target].unique()).all()):
        raise HTTPException(status_code=400, detail="Every holdout class must be represented in the deep benchmark training rows.")

    # Keep split controls available only to the splitter. Features and their
    # fitted vocabulary, imputation and scaling see the inner fit partition.
    cfg = SplitConfig.model_validate({
        "strategy": split_strategy or "random", "group_col": lock.get("group_col") if lock else None,
        "time_col": lock.get("time_col") if lock else None, "gap": lock.get("gap", 0) if lock else 0,
        "test_size": 0.2, "random_seed": 42,
    })
    try:
        selection = LeakageSafeSplitter(cfg).split(train, target_col=target)
    except (ValueError, DataValidationError) as exc:
        raise HTTPException(status_code=400, detail="The development rows cannot support the requested validation split.") from exc
    if selection.audit_report is None or not selection.audit_report.passed:
        raise HTTPException(status_code=400, detail="The development split failed its leakage audit.")
    fit = train.iloc[selection.train_indices].loc[:, columns]
    verify_model_fit_scope(active_df, columns, fit.index)
    validation = train.iloc[selection.test_indices].loc[:, columns]
    if len(fit) < 2 or len(validation) < 2:
        raise HTTPException(status_code=400, detail="At least two rows are required in each development partition.")
    if is_clf and (fit[target].nunique() < 2 or not validation[target].isin(fit[target].unique()).all()):
        raise HTTPException(status_code=400, detail="Development validation requires every validation class in the fit partition.")
    X_tr, y_tr, _inferred_task, preprocessor = _wb()._prepare_xy_fitted(fit, target)
    try:
        X_va = preprocessor.transform(validation.drop(columns=[target]))
        X_te = preprocessor.transform(test.drop(columns=[target]))
    except (FeatureEngineeringError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="The evaluation predictors do not match the fitted schema.") from exc
    y_va, y_te = validation[target], test[target]

    from sklearn.metrics import f1_score, r2_score

    def score(y_true: pd.Series, predicted: np.ndarray) -> float:
        metric = f1_score(y_true, predicted, average="weighted", zero_division=0) if is_clf else r2_score(y_true, predicted)
        if not np.isfinite(metric):
            raise EvaluationError("The benchmark metric is unavailable.")
        return float(metric)

    benchmark = BaselineBenchmarkSuite.run_classification_detailed if is_clf else BaselineBenchmarkSuite.run_regression_detailed
    baseline_evidence: BaselineEvidence = {}
    baseline_predictions: dict[str, np.ndarray] = {}
    base_res, baseline_models = benchmark(
        X_tr, y_tr, X_va, y_va, evidence=baseline_evidence, predictions=baseline_predictions, fixed_hyperparameters=True,
    )
    rows: list[dict[str, Any]] = []
    evaluated: dict[str, Any] = {}
    for bname in base_res:
        label = f"Baseline: {bname}"
        evaluated[label] = baseline_models[bname]
        rows.append({
            "model": label, "family": "Baseline", "framework": baseline_models[bname].framework,
            "implementation": type(baseline_models[bname]).__name__, **baseline_feature_evidence(baseline_models[bname]),
            "score": score(y_va, baseline_predictions[bname]), "elapsed_sec": None, "loss_curve": [],
        })

    arch_map = {
        "ft_transformer": lambda: FTTransformerModel(d_model=24, n_heads=4, n_layers=2, epochs=req.epochs, task_type=task, track_carbon=False),
        "tabnet": lambda: TabNetModel(n_d=16, n_a=16, n_steps=3, epochs=req.epochs, task_type=task, track_carbon=False),
        "resnet_tabular": lambda: ResNetTabularModel(d_hidden=64, n_blocks=3, epochs=req.epochs, task_type=task, track_carbon=False),
        "mlp": lambda: MLPModel(hidden_dims=(64, 32), epochs=req.epochs, task_type=task, track_carbon=False),
        "cnn1d": lambda: CNN1DModel(epochs=req.epochs, task_type=task, track_carbon=False),
        "gnn_gcn": lambda: GraphNeuralNetworkModel(architecture="gcn", hidden_dim=24, epochs=req.epochs, task_type=task, track_carbon=False),
        "gnn_gat": lambda: GraphNeuralNetworkModel(architecture="gat", hidden_dim=24, epochs=req.epochs, task_type=task, track_carbon=False),
        "gnn_graphsage": lambda: GraphNeuralNetworkModel(architecture="graphsage", hidden_dim=24, epochs=req.epochs, task_type=task, track_carbon=False),
    }

    fitted_dl: dict[str, Any] = {}
    feature_importances: dict[str, list[dict[str, Any]]] = {}
    for arch in req.architectures:
        builder = arch_map.get(arch.lower())
        if builder is None:
            continue
        t0 = _wb().time.perf_counter()
        try:
            m = builder()
            m.fit(X_tr, y_tr)
            sc = score(y_va, m.predict(X_va))
            evaluated[m.name] = m
            elapsed = round(_wb().time.perf_counter() - t0, 3)
            loss_curve = [round(float(v), 5) for v in getattr(m, "loss_history_", [])[-40:]]
            rows.append({"model": m.name, "family": "Deep Learning", "framework": getattr(m, "framework", "pytorch"), "score": sc, "elapsed_sec": elapsed, "loss_curve": loss_curve})
            fitted_dl[arch] = {
                "model": m,
                "name": m.name,
                "feature_cols": list(X_tr.columns),
                "input_preprocessor": preprocessor,
                "metrics": {"f1_weighted" if is_clf else "r2": round(sc, 5), "elapsed_sec": elapsed},
                "target": target,
                "metric_partition": "development_validation",
            }
            _fi_raw = getattr(m, "feature_importances_", None)
            if _fi_raw is not None:
                fi = np.asarray(_fi_raw, dtype=float)
                top_i = np.argsort(fi)[::-1][:10]
                feature_importances[m.name] = [
                    {"feature": str(X_tr.columns[int(i)]), "importance": round(float(fi[int(i)]), 5)}
                    for i in top_i
                    if int(i) < len(X_tr.columns)
                ]
        except Exception as exc:
            _wb().logger.warning("deep_benchmark_candidate_failed", architecture=arch, error_type=type(exc).__name__)
            rows.append({
                "model": arch, "family": "Deep Learning", "framework": None, "score": None,
                "elapsed_sec": round(_wb().time.perf_counter() - t0, 3),
                "error": "Graph attention requires PyTorch and at most 4,000 training rows."
                if arch.lower() == "gnn_gat" else "This candidate could not be evaluated.",
                "loss_curve": [],
            })

    for row in rows:
        row.setdefault("n_features", X_tr.shape[1] if row["score"] is not None else None)
    rows.sort(key=lambda r: r["score"] if r["score"] is not None else -float("inf"), reverse=True)
    winner = next((row for row in rows if row["score"] is not None), None)
    reference = next((row for row in rows if row["family"] == "Baseline" and row["score"] is not None), None)
    holdout_scores: dict[str, float | None] = {}
    for finalist in (winner, reference):
        if finalist is None or finalist["model"] in holdout_scores:
            continue
        try:
            holdout_scores[finalist["model"]] = score(y_te, evaluated[finalist["model"]].predict(X_te))
        except Exception as exc:
            _wb().logger.warning("deep_benchmark_holdout_failed", candidate=finalist["model"], error_type=type(exc).__name__)
            holdout_scores[finalist["model"]] = None
    winner_test = holdout_scores.get(winner["model"]) if winner else None
    reference_test = holdout_scores.get(reference["model"]) if reference else None
    with study_lock(state):
        if not study.is_current(state):
            raise HTTPException(status_code=409, detail="The study or split changed during benchmarking. Run again on the current scope.")
        state["uap_dl_benchmark_df"] = pd.DataFrame([{k: v for k, v in r.items() if k != "loss_curve"} for r in rows])
        clear_supervisory_evaluation(state)
        state["uap_dl_models"] = fitted_dl
        outcome = f"Top={winner['model']} ({winner['score']:.4f})" if winner is not None else "No candidate or baseline produced a score."
        _wb().record_lineage(state, "Deep Learning", f"Benchmarked {len(fitted_dl)} architectures", outcome)
        return wb_cache_and_respond(
            state,
            sid,
            "s06_dl",
            {
                "target": target,
                "metric": "f1_weighted" if is_clf else "r2",
                "results": rows,
                "evaluation": {
                    "source": split_source, "strategy": split_strategy,
                    "n_train": len(train), "n_test": len(X_te),
                    "available_train_rows": training_rows, "available_test_rows": heldout_rows,
                    "holdout_sampling": holdout_sampling,
                    "available_holdout_class_counts": available_holdout_counts,
                    "holdout_class_counts": class_counts(test),
                    "input_columns": preprocessor.input_columns, "encoded_columns": preprocessor.output_columns,
                },
                "selection": {
                    "leaderboard_partition": "development_validation", "strategy": selection.strategy_used,
                    "n_fit": len(X_tr), "n_validation": len(X_va), "n_gap": len(train) - len(fit) - len(validation),
                    "baseline_hyperparameters": "configured_defaults_without_inner_tuning", "selected_model": winner["model"] if winner else None,
                    "reference_model": reference["model"] if reference else None,
                    "holdout_score": winner_test, "reference_holdout_score": reference_test,
                    "holdout_lift": winner_test - reference_test if winner_test is not None and reference_test is not None else None,
                },
                "feature_importances": feature_importances,
                "baseline_evidence": baseline_evidence,
            },
        )


def _prediction_frame(state: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Use the exact raw-input preparation retained by the active training run."""
    preprocessor = state.get("uap_active_input_preprocessor")
    if isinstance(preprocessor, WorkbenchInputPreprocessor):
        try:
            return preprocessor.transform(frame)
        except (FeatureEngineeringError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="The supplied values do not match the fitted input schema.") from exc
    # Older artifacts lack the raw-input preparation and require prepared features.
    feat_cols = state.get("uap_active_feature_cols") or []
    absent = [column for column in feat_cols if column not in frame.columns]
    if absent:
        raise HTTPException(
            status_code=422,
            detail=f"Missing prepared model inputs: {', '.join(absent)}. Retrain to enable fitted raw-input preparation.",
        )
    aligned = frame.loc[:, feat_cols].apply(pd.to_numeric, errors="coerce")
    invalid = aligned.columns[~np.isfinite(aligned.to_numpy(dtype=float, na_value=np.nan)).all(axis=0)]
    if len(invalid):
        raise HTTPException(status_code=422, detail=f"Prepared model inputs must be finite numbers: {', '.join(invalid)}.")
    return aligned


@router.post("/s06/predict-single", dependencies=[Depends(require_permission("model:read"))])
def s06_predict_single(req: SinglePredictReq, x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    model = state.get("uap_active_model")
    feat_cols = state.get("uap_active_feature_cols") or []
    if model is None or not feat_cols:
        raise HTTPException(status_code=400, detail="Train a model in Studio 06 first before scoring.")
    if any(isinstance(value, (list, dict)) for value in req.record.values()):
        raise HTTPException(status_code=422, detail="Prediction values must be scalar.")
    row_df = _prediction_frame(state, pd.DataFrame([req.record]))
    classification = is_classification_model(model)
    classes = getattr(model, "classes_", None) if classification else None
    try:
        raw_prediction = model.predict(row_df)
        predictions = (
            validate_predicted_labels(raw_prediction, expected_rows=1, classes=classes, expected_index=row_df.index)
            if classification
            else validate_numeric_predictions(raw_prediction, expected_rows=1, expected_index=row_df.index)
        )
    except EvaluationError as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc
    except Exception as exc:
        _wb().logger.warning("single_prediction_failed", error_type=type(exc).__name__)
        raise HTTPException(status_code=422, detail="Unable to score the provided features.") from exc
    probabilities = probability_classes = probability_error = None
    if classification and model_supports_class_probabilities(model):
        try:
            matrix, order = validate_model_probabilities(
                model.predict_proba(row_df), expected_rows=1, classes=classes, expected_index=row_df.index,
            )
            probabilities, probability_classes = matrix[0].tolist(), order.tolist()
        except EvaluationError as exc:
            probability_error = exc.message
        except Exception as exc:
            _wb().logger.warning("single_prediction_probabilities_failed", error_type=type(exc).__name__)
            probability_error = "The fitted model could not produce class probabilities."
    elif classification:
        probability_error = "The fitted model does not supply class probabilities."
    return wb_cache_and_respond(
        state,
        sid,
        "s06_predict_single",
        {
            "prediction": predictions[0], "probabilities": probabilities, "probability_classes": probability_classes,
            "probability_error": probability_error, "model": state.get("uap_active_model_name"),
        },
        include_state=False,
    )


@router.post("/s06/predict-batch", dependencies=[Depends(require_permission("model:read"))])
async def s06_predict_batch(
    file: UploadFile = File(...),
    x_session_id: str | None = Header(default="default"),
) -> dict[str, Any]:
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    model = state.get("uap_active_model")
    feat_cols = state.get("uap_active_feature_cols") or []
    if model is None or not feat_cols:
        raise HTTPException(status_code=400, detail="Train a model in Studio 06 before batch scoring.")
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="Batch scoring requires a CSV file.")
    raw = await _wb().read_upload_bounded(file)
    try:
        # Preserve raw category strings (e.g. "NA" or "001") exactly as single-record
        # JSON does; the fitted schema parses numeric and datetime columns afterward.
        inc_df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="The uploaded CSV could not be parsed.") from exc
    if inc_df.empty:
        raise HTTPException(status_code=400, detail="The CSV must contain at least one record.")
    ref_df = state.get("uap_df")
    target = state.get("uap_active_model_target") or (_wb().get_selected_targets(state, ref_df) or ["target"])[0]
    aligned = _prediction_frame(state, inc_df)
    try:
        raw_predictions = model.predict(aligned)
        if is_classification_model(model):
            preds = validate_predicted_labels(
                raw_predictions, expected_rows=len(aligned), classes=getattr(model, "classes_", None),
                expected_index=aligned.index,
            )
        else:
            preds = validate_numeric_predictions(
                raw_predictions, expected_rows=len(aligned), expected_index=aligned.index,
            )
    except (EvaluationError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Unable to score the provided features.") from exc
    scored = inc_df.copy()
    scored[f"predicted_{target}"] = preds
    state["uap_future_prediction_result"] = {"n_rows": len(scored), "preview": scored.head(100).to_dict(orient="records"), "scored_df": scored}
    return wb_cache_and_respond(
        state,
        sid,
        "s06_predict_batch",
        {"n_rows": len(scored), "columns": list(scored.columns), "preview": scored.head(100).to_dict(orient="records")},
        include_state=False,
    )


# ---------------------------------------------------------------------------
# Studio 07 — Responsible AI (Explainability, Fairness & Governance)
# ---------------------------------------------------------------------------

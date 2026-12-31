"""Enterprise Leakage-Safe AutoML Pipeline Search with Stratified/Group/TimeSeries CV, ColumnTransformer Pipelines, Baselines, HPO & Ensembling."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from omniforge.automl.optimizer import HyperparameterOptimizer
from omniforge.core.carbon import CarbonTracker
from omniforge.core.exceptions import AutoMLError
from omniforge.core.logging import get_logger
from omniforge.core.task_inference import infer_supervised_task
from omniforge.core.types import CarbonReport, TaskType
from omniforge.data.splitting import (
    LeakageAuditReport,
    LeakageSafePipelineBuilder,
    LeakageSafeSplitter,
    SplitConfig,
    SplitStrategyType,
)
from omniforge.evaluation.auc_evidence import MAX_AUC_ROWS, NativeAUCEvidence
from omniforge.evaluation.paired_comparison import paired_score_interval
from omniforge.features.inference import WorkbenchInputPreprocessor, nonconstant_predictors
from omniforge.models.base import BaseOmniForgeModel
from omniforge.models.baselines import (
    BaselineBenchmarkSuite,
    BaselineEvidence,
    LogisticBaseline,
    baseline_feature_evidence,
    strongest_scored_reference,
)
from omniforge.models.classical import ClassicalMLModel
from omniforge.models.deep.cnn import CNN1DModel
from omniforge.models.deep.mlp import MLPModel
from omniforge.models.deep.transformers import TabularTransformerModel
from omniforge.models.ensemble import VotingEnsembleModel

logger = get_logger(__name__)


def _candidate_for_refit(model: BaseOmniForgeModel) -> BaseOmniForgeModel:
    """Copy native candidate configuration without copying disposable fitted trees.

    Only known native wrappers use this path. Other wrappers and subclasses
    retain the existing deep-copy behavior until their refit contract is tested.
    """
    if type(model) is ClassicalMLModel:
        return cast(BaseOmniForgeModel, clone(model))
    if type(model) is VotingEnsembleModel:
        return VotingEnsembleModel(
            estimators=[_candidate_for_refit(member) for member in model.estimators],
            weights=copy.deepcopy(model.weights),
            task_type=model.task_type,
            random_seed=model.random_seed,
            track_carbon=model.track_carbon,
            country_iso=model.country_iso,
            **copy.deepcopy(model.hyperparameters),
        )
    return copy.deepcopy(model)


def _execution_details(model: BaseOmniForgeModel) -> dict[str, Any]:
    """Describe fitted implementations separately from candidate identifiers."""
    estimator = getattr(model, "_estimator", None)
    implementation = estimator if estimator is not None else model
    requested = getattr(model, "algorithm", None)
    fallback = isinstance(model, ClassicalMLModel) and requested in {"xgboost", "lightgbm", "catboost"} and model.framework != requested
    details: dict[str, Any] = {
        "requested_algorithm": requested,
        "framework": model.framework,
        "estimator_class": f"{type(implementation).__module__}.{type(implementation).__qualname__}",
        "used_fallback": fallback,
        "fallback_reason": f"Optional {requested} package unavailable; fitted {type(implementation).__name__}." if fallback else None,
    }
    if isinstance(model, VotingEnsembleModel):
        details["members"] = [_execution_details(member) for member in model.estimators]
        details["used_fallback"] = any(member["used_fallback"] for member in details["members"])
        if details["used_fallback"]:
            details["fallback_reason"] = "One or more ensemble members used an optional-package fallback; see members."
    return details


@dataclass
class AutoMLResult:
    """Comprehensive deliverable returned by :class:`AutoMLPipelineSearch`."""

    task_type: TaskType
    best_model_name: str
    best_model: BaseOmniForgeModel
    best_score: float
    primary_metric: str
    leaderboard: list[dict[str, Any]]
    baseline_benchmarks: dict[str, dict[str, float]]
    lift_over_best_baseline: float | None
    carbon_report: CarbonReport | None = None
    elapsed_seconds: float = 0.0
    leakage_audit: LeakageAuditReport | None = None
    cv_summary: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # C3 Green-AI: budget constraints & Pareto frontier.
    max_carbon_grams_co2e: float | None = None
    max_inference_latency_ms: float | None = None
    pareto_frontier: list[dict[str, Any]] = field(default_factory=list)
    test_indices: np.ndarray | None = None
    auc_holdout: NativeAUCEvidence | None = field(default=None, repr=False, compare=False)


class _ChampionEstimator(BaseEstimator):
    """Expose the exact fitted OmniForge model through a scikit-learn pipeline."""

    def __init__(self, model: BaseOmniForgeModel) -> None:
        self.model = model

    def __sklearn_is_fitted__(self) -> bool:
        return self.model.is_fitted_

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> _ChampionEstimator:
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def score(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> float:
        return self.model.score(X, y)

    @property
    def classes_(self) -> np.ndarray | None:
        return self.model.classes_

    @property
    def supports_class_probabilities(self) -> bool:
        return self.model.supports_class_probabilities


class AutoMLPipelineSearch:
    """AutoML search with Stratified, Group, and TimeSeriesSplit CV.

    ``select_k_features`` applies only to fold-local CV diagnostics for
    supported candidates. Production candidate fits, refits, and predictions
    use the provided predictor columns.

    ``time_budget_seconds`` is a soft scheduling budget measured from entry to
    ``fit``. In-flight fits are not interrupted; mandatory final refitting and
    independent evaluation run to completion. It is not an HTTP deadline.
    """

    def __init__(
        self,
        *,
        task_type: TaskType | None = None,
        time_budget_seconds: float = 90.0,
        tune_top_k: int = 2,
        tune_trials: int = 8,
        enable_ensembling: bool = True,
        include_deep: bool = True,
        split_strategy: SplitStrategyType = "auto",
        strict_duplicates: bool = False,
        cv_folds: int = 3,
        group_col: str | None = None,
        time_col: str | None = None,
        gap: int = 0,
        use_cv_pipeline: bool = True,
        select_k_features: int | None = None,
        random_seed: int = 42,
        max_carbon_grams_co2e: float | None = None,
        max_inference_latency_ms: float | None = None,
    ) -> None:
        self.task_type = task_type
        self.time_budget_seconds = float(time_budget_seconds)
        if not np.isfinite(self.time_budget_seconds) or self.time_budget_seconds <= 0:
            raise AutoMLError("The AutoML scheduling budget must be finite and positive.")
        self.tune_top_k = max(1, int(tune_top_k))
        self.tune_trials = max(2, int(tune_trials))
        self.enable_ensembling = enable_ensembling
        self.include_deep = include_deep
        self.split_strategy: SplitStrategyType = split_strategy
        self.strict_duplicates = strict_duplicates
        self.cv_folds = max(2, int(cv_folds))
        self.group_col = group_col
        self.time_col = time_col
        self.gap = int(gap)
        if self.gap < 0:
            raise AutoMLError("A chronological gap must be nonnegative.")
        self.use_cv_pipeline = use_cv_pipeline
        self.select_k_features = select_k_features
        self.random_seed = random_seed
        # Green-AI budgets (C3): None means unconstrained.
        self.max_carbon_grams_co2e = (
            None if max_carbon_grams_co2e is None else float(max_carbon_grams_co2e)
        )
        self.max_inference_latency_ms = (
            None if max_inference_latency_ms is None else float(max_inference_latency_ms)
        )

    @staticmethod
    def infer_task_type(y: pd.Series | np.ndarray) -> TaskType:
        """Infer binary classification, multiclass classification, or regression from target."""
        return infer_supervised_task(y)

    @staticmethod
    def pareto_frontier(
        rows: list[dict[str, Any]],
        primary_metric: str,
        *,
        higher_is_better: bool,
    ) -> list[dict[str, Any]]:
        """Compute the non-dominated 3D Pareto frontier (metric × latency × carbon).

        A row dominates another when it is at least as good on all three objectives and
        strictly better on at least one. Metric is maximized when ``higher_is_better``;
        latency (ms per 1k) and carbon (grams CO2eq) are always minimized.
        Rows missing latency/carbon are treated as unconstrained (infinite objective)
        and never dominate fully-measured rows unless they also tie on the available axes.
        """
        if not rows:
            return []

        def objective(r: dict[str, Any]) -> tuple[float, float, float]:
            metric = float(r[primary_metric])
            if not higher_is_better:
                metric = -metric
            latency = float(r.get("inference_latency_ms_per_1k", float("inf")))
            carbon = float(r.get("carbon_gco2e", float("inf")))
            return (metric, -latency, -carbon)  # negate so all-maximize = non-dominated sort

        # Sort descending by primary objective for efficient sweep; then filter dominated.
        def valid_metric(row: dict[str, Any]) -> bool:
            value = row.get(primary_metric)
            if value is None or isinstance(value, bool):
                return False
            try:
                return bool(np.isfinite(float(value)))
            except (TypeError, ValueError, OverflowError):
                return False

        ordered = sorted(filter(valid_metric, rows), key=objective, reverse=True)
        frontier: list[dict[str, Any]] = []
        # Non-dominated in 3D: track the Pareto-optimal set via pairwise comparison.
        for r in ordered:
            m, latency, c = objective(r)
            dominated = False
            for f in frontier:
                fm, fl, fc = objective(f)
                if fm >= m and fl >= latency and fc >= c and (fm > m or fl > latency or fc > c):
                    dominated = True
                    break
            if not dominated:
                frontier.append(r)
        # Stable, deterministic order by metric desc.
        frontier.sort(key=objective, reverse=True)
        return frontier

    def _fit_measured(self, model: BaseOmniForgeModel, X_tr: pd.DataFrame, y_tr: pd.Series | np.ndarray) -> float:
        """Fit ``model`` under a CarbonTracker and return emissions in grams CO2eq."""
        tracker = CarbonTracker(f"automl_candidate_{getattr(model, 'name', 'candidate')}", enabled=True)
        with tracker:
            model.fit(X_tr, y_tr)
        return float(tracker.report.emissions_g_co2eq) if tracker.report is not None else 0.0

    def _inference_latency_ms_per_1k(self, model: BaseOmniForgeModel, X_va: pd.DataFrame | np.ndarray) -> float:
        """Measure predict latency on up to 1k validation rows, scaled to ms per 1k rows."""
        bench = X_va[:1000] if hasattr(X_va, "__getitem__") else X_va
        n = max(1, len(bench))
        t0 = time.perf_counter()
        model.predict(bench)
        elapsed_s = time.perf_counter() - t0
        return (elapsed_s / n) * 1_000_000.0

    def _budget_rejected(self, reason: str, carbon_g: float, latency_ms: float) -> bool:
        if self.max_carbon_grams_co2e is not None and carbon_g > self.max_carbon_grams_co2e:
            logger.warning(
                "automl_budget_rejected", reason=reason, budget="carbon",
                carbon_g=round(carbon_g, 4), limit=self.max_carbon_grams_co2e,
            )
            return True
        if self.max_inference_latency_ms is not None and latency_ms > self.max_inference_latency_ms:
            logger.warning(
                "automl_budget_rejected", reason=reason, budget="inference_latency",
                latency_ms=round(latency_ms, 2), limit=self.max_inference_latency_ms,
            )
            return True
        return False

    def _sklearn_estimator_for_cv(
        self,
        alg: str,
        is_clf: bool,
        n_rows: int = 0,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Return a fresh scikit-learn estimator for fold-isolated ColumnTransformer Pipeline CV."""
        hp = dict(params or {})
        if is_clf:
            if alg == "random_forest":
                return RandomForestClassifier(
                    n_estimators=int(hp.get("n_estimators", 100)),
                    max_depth=hp.get("max_depth"),
                    random_state=self.random_seed,
                    n_jobs=-1,
                )
            if alg == "extra_trees":
                return ExtraTreesClassifier(
                    n_estimators=int(hp.get("n_estimators", 100)),
                    max_depth=hp.get("max_depth"),
                    random_state=self.random_seed,
                    n_jobs=-1,
                )
            if alg == "gradient_boosting":
                if n_rows > 3000 and not hp:
                    return HistGradientBoostingClassifier(max_iter=100, random_state=self.random_seed)
                return GradientBoostingClassifier(
                    n_estimators=int(hp.get("n_estimators", 80)),
                    learning_rate=float(hp.get("learning_rate", 0.1)),
                    max_depth=int(hp.get("max_depth", 3)),
                    random_state=self.random_seed,
                )
            return LogisticRegression(max_iter=500, random_state=self.random_seed)
        if alg == "random_forest":
            return RandomForestRegressor(
                n_estimators=int(hp.get("n_estimators", 100)),
                max_depth=hp.get("max_depth"),
                random_state=self.random_seed,
                n_jobs=-1,
            )
        if alg == "extra_trees":
            return ExtraTreesRegressor(
                n_estimators=int(hp.get("n_estimators", 100)),
                max_depth=hp.get("max_depth"),
                random_state=self.random_seed,
                n_jobs=-1,
            )
        if alg == "gradient_boosting":
            if n_rows > 3000 and not hp:
                return HistGradientBoostingRegressor(max_iter=100, random_state=self.random_seed)
            return GradientBoostingRegressor(
                n_estimators=int(hp.get("n_estimators", 80)),
                learning_rate=float(hp.get("learning_rate", 0.1)),
                max_depth=int(hp.get("max_depth", 3)),
                random_state=self.random_seed,
            )
        return Ridge(alpha=float(hp.get("alpha", 1.0)))

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        *,
        groups: pd.Series | np.ndarray | None = None,
        time_values: pd.Series | np.ndarray | None = None,
        holdout: tuple[pd.DataFrame, pd.Series] | None = None,
        holdout_strategy: str | None = None,
        capture_auc_evidence: bool = False,
    ) -> AutoMLResult:
        """Search on development data and evaluate on the supplied or internally reserved holdout.

        A supplied holdout must be reserved independently by the caller. Returned
        test positions refer to those held-out rows, appended after the development rows.
        Opt in to collecting ephemeral binary AUC evidence when the caller can
        validate and hold the reserved partition in its own runtime scope.
        """
        t0 = time.perf_counter()
        X_work = X.reset_index(drop=True).copy()
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or len(y_arr) != len(X_work):
            raise AutoMLError("AutoML requires one target value per predictor row.")
        task = self.task_type or self.infer_task_type(y_arr)
        is_clf = task in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION)
        primary_metric = "f1_weighted" if is_clf else "rmse"

        # Split-control columns guide evaluation and never become model inputs.
        split_frame = X_work.copy()
        if (self.group_col and groups is not None) or (self.time_col and time_values is not None):
            raise AutoMLError("Supply a split control as either a named column or an aligned vector.")
        controls = [column for column in (self.group_col, self.time_col) if column is not None]
        if any(column not in split_frame.columns for column in controls):
            raise AutoMLError("A named split-control column is absent from the input data.")
        requested_group = self.group_col is not None or groups is not None or self.split_strategy == "group"
        requested_time = self.time_col is not None or time_values is not None or self.split_strategy == "time_series"
        if (
            requested_group and requested_time
            or requested_group and self.split_strategy not in {"auto", "group"}
            or requested_time and self.split_strategy not in {"auto", "time_series"}
            or self.gap and not requested_time
        ):
            raise AutoMLError("Select one compatible grouped or chronological split protocol. Embargo gaps require chronology.")

        def add_split_column(name: str, values: np.ndarray) -> str:
            if values.shape != (len(split_frame),):
                raise AutoMLError("Split metadata must supply one value per input row.")
            while name in split_frame.columns:
                name += "_"
            split_frame[name] = values
            return name

        target_tmp_col = add_split_column("__uap_automl_target__", y_arr)
        eff_group_col = add_split_column("__uap_automl_group__", np.asarray(groups)) if groups is not None else self.group_col
        eff_time_col = add_split_column("__uap_automl_time__", np.asarray(time_values)) if time_values is not None else self.time_col
        if eff_group_col is not None:
            if split_frame[eff_group_col].isna().any():
                raise AutoMLError("Grouped evaluation requires observed group membership for each development row.")
            split_frame[eff_group_col] = split_frame[eff_group_col].astype("string")

        split_cfg = SplitConfig(
            strategy=self.split_strategy,
            test_size=0.25 if holdout is not None else 0.20,
            val_size=0.0 if holdout is not None else 0.20,
            cv_folds=self.cv_folds,
            group_col=eff_group_col,
            time_col=eff_time_col,
            gap=self.gap,
            random_seed=self.random_seed,
            strict_duplicates=self.strict_duplicates,
        )
        splitter = LeakageSafeSplitter(split_cfg)
        split_res = splitter.split(split_frame, target_col=target_tmp_col)
        tr_idx = split_res.train_indices
        va_idx = split_res.val_indices
        te_idx = split_res.test_indices
        if holdout is not None:
            X_holdout, y_holdout = holdout
            if X_holdout.empty or not X_holdout.columns.equals(X_work.columns) or not X_holdout.index.equals(y_holdout.index):
                raise AutoMLError("The holdout requires observed targets, aligned rows, and the development predictor schema.")
            va_idx = split_res.test_indices
            te_idx = np.arange(len(X_work), len(X_work) + len(X_holdout))
        if len(va_idx) == 0:
            raise AutoMLError(
                "AutoML requires separate training, validation and test partitions.",
                suggestions=["Provide more rows or independent groups for the selected split strategy."],
            )
        if split_res.audit_report is not None and not split_res.audit_report.passed:
            raise AutoMLError(
                "AutoML split failed its independence checks. " + " ".join(split_res.audit_report.warnings),
                suggestions=["Resolve cross-split duplicates or review the selected split controls, then retry."],
            )
        if is_clf and len(np.unique(y_arr[tr_idx])) < 2:
            raise AutoMLError(
                "AutoML classification training requires at least two classes in the training partition.",
                suggestions=["Provide more examples of each class or review the split strategy."],
            )
        split_cfg = split_cfg.model_copy(update={"strategy": cast(SplitStrategyType, split_res.strategy_used)})

        raw_predictors = X_work.drop(columns=controls)
        input_columns = nonconstant_predictors(raw_predictors.iloc[tr_idx])
        if not input_columns:
            raise AutoMLError("No nonconstant predictors remain on the training partition.")
        X_work = X_work.loc[:, input_columns]

        # Predictor matrix excludes temporary audit columns
        X_tr = X_work.iloc[tr_idx].reset_index(drop=True)
        X_va = X_work.iloc[va_idx].reset_index(drop=True)
        y_tr = y_arr[tr_idx]
        y_va = y_arr[va_idx]

        # Reuse the split's chronological positions, preserving the original
        # clock precision. Diagnostic CV and HPO start from the declared raw
        # predictors so their training folds determine the fitted representation.
        cv_X = raw_predictors.iloc[tr_idx].reset_index(drop=True)
        cv_y = y_tr
        cv_groups = split_frame.iloc[tr_idx][eff_group_col].to_numpy() if eff_group_col is not None else None

        def _score_model(
            model: BaseOmniForgeModel, X_eval: pd.DataFrame = X_va, y_eval: np.ndarray = y_va
        ) -> float:
            preds = model.predict(X_eval)
            if is_clf:
                return float(f1_score(y_eval, preds, average="weighted", zero_division=0))
            return float(root_mean_squared_error(y_eval, preds))

        def _fit_with_budget(name: str, model: BaseOmniForgeModel) -> dict[str, float] | None:
            started_at = time.perf_counter()
            carbon_g = self._fit_measured(model, X_tr, y_tr)
            fit_time_s = time.perf_counter() - started_at
            latency_ms = self._inference_latency_ms_per_1k(model, X_va)
            if self._budget_rejected(name, carbon_g, latency_ms):
                return None
            return {
                "fit_time_s": round(fit_time_s, 4),
                "inference_latency_ms_per_1k": round(latency_ms, 4),
                "carbon_gco2e": round(carbon_g, 6),
            }

        cv_summary: list[dict[str, Any]] = []

        preparation_done = time.perf_counter()
        with CarbonTracker("automl_pipeline_search") as tracker:
            # 1. Mandatory Strong Baseline Benchmark (strictly fitted on X_tr, evaluated on X_va)
            benchmark = (
                BaselineBenchmarkSuite.run_classification_detailed
                if is_clf else BaselineBenchmarkSuite.run_regression_detailed
            )
            baseline_preprocessor = WorkbenchInputPreprocessor(mode="numeric").fit(X_tr)
            validation_baseline_inputs = baseline_preprocessor.transform(X_tr)
            validation_evidence: BaselineEvidence = {}
            validation_baselines, baseline_models = benchmark(
                validation_baseline_inputs, y_tr, baseline_preprocessor.transform(X_va), y_va,
                self.random_seed, evidence=validation_evidence,
            )
            validation_reference = strongest_scored_reference(
                validation_baselines, validation_evidence, primary_metric, higher_is_better=is_clf,
            )

            leaderboard: list[dict[str, Any]] = [
                {
                    "model": name,
                    "family": "baseline",
                    **baseline_feature_evidence(baseline_models[name]),
                    primary_metric: scores[primary_metric],
                    "split_strategy": split_res.strategy_used,
                    "fit_time_s": 0.0,
                }
                for name, scores in validation_baselines.items()
            ]
            fitted_candidates: list[tuple[str, float, BaseOmniForgeModel]] = []
            all_fitted_models: dict[str, BaseOmniForgeModel] = dict(baseline_models)

            # 2. Candidate model screening (+ optional fold-isolated sklearn ColumnTransformer Pipeline CV)
            alg_list = (
                ["random_forest", "extra_trees", "gradient_boosting", "xgboost", "lightgbm", "logistic_regression"]
                if is_clf
                else ["random_forest", "extra_trees", "gradient_boosting", "xgboost", "lightgbm", "ridge"]
            )
            cv_supported = {"random_forest", "extra_trees", "gradient_boosting", "logistic_regression", "ridge"}
            for alg in alg_list:
                if time.perf_counter() - t0 > self.time_budget_seconds * 0.55:
                    break
                try:
                    m = ClassicalMLModel(alg, task_type=task, random_seed=self.random_seed, track_carbon=False)
                    measurements = _fit_with_budget(alg, m)
                    if measurements is None:
                        continue
                    sc = _score_model(m)
                    row_entry: dict[str, Any] = {
                        "model": alg,
                        "family": "classical_ml",
                        primary_metric: round(sc, 6),
                        "split_strategy": split_res.strategy_used,
                        **measurements,
                    }
                    # Fold-isolated Pipeline + ColumnTransformer CV (StratifiedKFold / GroupKFold / TimeSeriesSplit)
                    if (
                        self.use_cv_pipeline
                        and alg in cv_supported
                        and len(cv_X) >= 15
                        and (time.perf_counter() - t0 < self.time_budget_seconds * 0.50)
                    ):
                        try:
                            est = self._sklearn_estimator_for_cv(alg, is_clf, n_rows=len(cv_X))
                            cv_res = LeakageSafePipelineBuilder.cross_validate_leakage_free(
                                cv_X,
                                cv_y,
                                est,
                                task_type=task,
                                split_config=split_cfg,
                                groups=cv_groups,
                                select_k_features=self.select_k_features,
                            )
                            row_entry["cv_strategy"] = cv_res["cv_strategy"]
                            row_entry["cv_mean"] = cv_res["test_mean"]
                            row_entry["cv_std"] = cv_res["test_std"]
                            row_entry["overfit_gap"] = cv_res["overfit_gap"]
                            if self.select_k_features is not None:
                                row_entry["cv_select_k_features_requested"] = self.select_k_features
                            cv_summary.append(
                                {
                                    "model": alg,
                                    "cv_strategy": cv_res["cv_strategy"],
                                    "n_splits": cv_res["n_splits"],
                                    "metric": cv_res["metric"],
                                    "cv_mean": cv_res["test_mean"],
                                    "cv_std": cv_res["test_std"],
                                    "train_mean": cv_res["train_mean"],
                                    "overfit_gap": cv_res["overfit_gap"],
                                    "cv_select_k_features_requested": self.select_k_features,
                                }
                            )
                        except Exception as cv_exc:
                            logger.debug("pipeline_cv_skipped", algorithm=alg, error=str(cv_exc))

                    leaderboard.append(row_entry)
                    fitted_candidates.append((alg, sc, m))
                except Exception as exc:
                    logger.warning("automl_candidate_failed", algorithm=alg, error=str(exc))

            if self.include_deep and (time.perf_counter() - t0 < self.time_budget_seconds * 0.75):
                deep_specs: list[tuple[str, BaseOmniForgeModel]] = [
                    (
                        "deep_mlp",
                        MLPModel(
                            hidden_dims=(64, 32),
                            epochs=40,
                            task_type=task,
                            random_seed=self.random_seed,
                            track_carbon=False,
                        ),
                    ),
                    (
                        "deep_cnn1d",
                        CNN1DModel(
                            epochs=30,
                            task_type=task,
                            random_seed=self.random_seed,
                            track_carbon=False,
                        ),
                    ),
                    (
                        "deep_tabular_transformer",
                        TabularTransformerModel(
                            epochs=30,
                            task_type=task,
                            random_seed=self.random_seed,
                            track_carbon=False,
                        ),
                    ),
                ]
                for d_name, d_model in deep_specs:
                    if time.perf_counter() - t0 > self.time_budget_seconds * 0.8:
                        break
                    try:
                        measurements = _fit_with_budget(d_name, d_model)
                        if measurements is None:
                            continue
                        sc = _score_model(d_model)
                        leaderboard.append(
                            {
                                "model": d_name,
                                "family": "deep_learning",
                                primary_metric: round(sc, 6),
                                "split_strategy": split_res.strategy_used,
                                **measurements,
                            }
                        )
                        fitted_candidates.append((d_name, sc, d_model))
                    except Exception as exc:
                        logger.warning("automl_deep_candidate_failed", model=d_name, error=str(exc))

            # 3. Bayesian Hyperparameter Tuning of top tree candidates via Inner CV on (cv_X, cv_y)
            # Inner HPO uses training folds. Validation only screens and ranks candidates.
            fitted_candidates.sort(key=lambda t: t[1], reverse=is_clf)
            top_tunable = [
                name for name, _, _ in fitted_candidates if name in ("random_forest", "gradient_boosting", "extra_trees")
            ][: self.tune_top_k]
            inner_folds: list[tuple[np.ndarray, np.ndarray]] = []
            if top_tunable and len(cv_X) >= 6:
                try:
                    inner_cfg = SplitConfig(
                        strategy=split_cfg.strategy,
                        test_size=0.20,
                        cv_folds=max(2, min(3, self.cv_folds)),
                        group_col=split_cfg.group_col,
                        time_col=split_cfg.time_col,
                        gap=split_cfg.gap,
                        random_seed=self.random_seed,
                    )
                    inner_cv_obj, inner_cv_groups = LeakageSafeSplitter(inner_cfg).build_cv_splitter(
                        cv_X, cv_y, is_classification=is_clf, groups=cv_groups
                    )
                    inner_folds = [
                        (np.asarray(f_tr, dtype=int), np.asarray(f_va, dtype=int))
                        for f_tr, f_va in inner_cv_obj.split(cv_X, cv_y, inner_cv_groups)
                        if len(f_tr) > 0 and len(f_va) > 0
                    ]
                except Exception as exc:
                    logger.debug("inner_hpo_cv_fallback", error=str(exc))

            for alg in top_tunable if inner_folds else ():
                if time.perf_counter() - t0 > self.time_budget_seconds * 0.85:
                    break
                space: dict[str, dict[str, Any]] = (
                    {
                        "n_estimators": {"type": "int", "low": 50, "high": 220},
                        "max_depth": {"type": "int", "low": 3, "high": 12},
                    }
                    if alg in ("random_forest", "extra_trees")
                    else {
                        "n_estimators": {"type": "int", "low": 50, "high": 220},
                        "learning_rate": {"type": "float", "low": 0.02, "high": 0.2, "log": True},
                        "max_depth": {"type": "int", "low": 3, "high": 8},
                    }
                )
                hpo = HyperparameterOptimizer(
                    strategy="bayesian",
                    direction="maximize" if is_clf else "minimize",
                    max_trials=self.tune_trials,
                    time_budget_seconds=max(5.0, self.time_budget_seconds * 0.2),
                    random_seed=self.random_seed,
                )

                def _trial_obj(params: dict[str, Any], _alg: str = alg) -> float:
                    fold_scores: list[float] = []
                    for f_tr, f_va in inner_folds:
                        cand = ClassicalMLModel(
                            _alg, task_type=task, random_seed=self.random_seed, track_carbon=False, **params
                        )
                        cand.fit(cv_X.iloc[f_tr].reset_index(drop=True), cv_y[f_tr])
                        f_preds = cand.predict(cv_X.iloc[f_va].reset_index(drop=True))
                        f_sc = (
                            float(f1_score(cv_y[f_va], f_preds, average="weighted", zero_division=0))
                            if is_clf
                            else float(root_mean_squared_error(cv_y[f_va], f_preds))
                        )
                        fold_scores.append(f_sc)
                    return float(np.mean(fold_scores))

                hpo_res = hpo.optimize(space, _trial_obj)
                tuned = ClassicalMLModel(
                    alg, task_type=task, random_seed=self.random_seed, track_carbon=False, **hpo_res.best_params
                )
                t_name = f"{alg}_tuned"
                measurements = _fit_with_budget(t_name, tuned)
                if measurements is None:
                    continue
                sc = _score_model(tuned)
                leaderboard.append(
                    {
                        "model": t_name,
                        "family": "automl_tuned",
                        primary_metric: round(sc, 6),
                        "split_strategy": split_res.strategy_used,
                        **measurements,
                    }
                )
                fitted_candidates.append((t_name, sc, tuned))

            # 4. Independent refit candidates keep screening models unmutated.
            fitted_candidates.sort(key=lambda t: t[1], reverse=is_clf)
            if (self.enable_ensembling and len(fitted_candidates) >= 2
                    and time.perf_counter() - t0 < self.time_budget_seconds):
                top_models = [_candidate_for_refit(m) for _, _, m in fitted_candidates[:3]]
                ens = VotingEnsembleModel(
                    estimators=top_models, task_type=task, random_seed=self.random_seed, track_carbon=False
                )
                ens_name = "automl_top3_ensemble"
                measurements = _fit_with_budget(ens_name, ens)
                if measurements is not None:
                    sc = _score_model(ens)
                    leaderboard.append(
                        {
                            "model": ens_name,
                            "family": "ensemble",
                            primary_metric: round(sc, 6),
                            "split_strategy": split_res.strategy_used,
                            **measurements,
                        }
                    )
                    fitted_candidates.append((ens_name, sc, ens))

            if not fitted_candidates:
                raise AutoMLError(
                    "No candidate model completed within the configured search limits.",
                    suggestions=["Review candidate failures or increase the time, carbon, or inference latency limit."],
                )

            search_done = time.perf_counter()
            # Freeze selection before reading the independent test partition.
            for cand_name, _, cand_model in fitted_candidates:
                all_fitted_models[cand_name] = cand_model
            fitted_candidates.sort(key=lambda t: t[1], reverse=is_clf)
            best_name, best_val_score, best_cand_model = fitted_candidates[0]
            development_indices = np.concatenate([tr_idx, va_idx])
            X_dev = X_work.iloc[development_indices].reset_index(drop=True)
            y_dev = y_arr[development_indices]
            X_test, y_test = (
                (holdout[0].loc[:, input_columns].reset_index(drop=True), holdout[1].to_numpy())
                if holdout is not None
                else (X_work.iloc[te_idx].reset_index(drop=True), y_arr[te_idx])
            )

            best_model = _candidate_for_refit(best_cand_model).fit(X_dev, y_dev)
            refit_done = time.perf_counter()
            best_predictions = best_model.predict(X_test)
            best_test_score = float(f1_score(y_test, best_predictions, average="weighted", zero_division=0)) if is_clf else float(root_mean_squared_error(y_test, best_predictions))
            test_evidence: BaselineEvidence = {}
            baseline_predictions: dict[str, np.ndarray] = {}
            baseline_preprocessor = WorkbenchInputPreprocessor(mode="numeric").fit(X_dev)
            baseline_test_inputs = baseline_preprocessor.transform(X_test)
            baselines, test_models = benchmark(
                baseline_preprocessor.transform(X_dev), y_dev, baseline_test_inputs, y_test,
                self.random_seed, evidence=test_evidence, predictions=baseline_predictions,
            )
            # The L1 logistic reference is fixed by protocol, not selected from
            # test scores. Champion selection was frozen on development data.
            auc_holdout = None
            strategy = holdout_strategy if holdout is not None else split_res.strategy_used
            if (capture_auc_evidence and task == TaskType.BINARY_CLASSIFICATION
                    and strategy in {"random", "stratified"} and len(y_test) <= MAX_AUC_ROWS):
                reference = next((model for model in test_models.values() if isinstance(model, LogisticBaseline)), None)
                row_ids = holdout[1].index if holdout is not None else X.index.take(te_idx)
                # For supplied data, positional disjointness inside the
                # development splitter cannot certify disjoint source IDs.
                disjoint = holdout is None or (X.index.is_unique and X.index.intersection(row_ids).empty)
                if reference is not None and disjoint:
                    try:
                        auc_holdout = NativeAUCEvidence.capture(
                            X_test, y_test, row_ids, best_model, baseline_test_inputs, reference,
                            source="split_lock" if holdout is not None else "internal_split",
                        )
                    except Exception as exc:
                        # Optional inference evidence cannot break a completed
                        # training run or fall back to fitted/validation labels.
                        logger.debug("heldout_auc_capture_unavailable", error_type=type(exc).__name__)
            test_reference = strongest_scored_reference(baselines, test_evidence, primary_metric, higher_is_better=is_clf)
            best_bl_score = test_reference[1] if test_reference is not None else None
            comparison = {"status": "unavailable", "reason": "Reference suite incomplete."}
            if test_reference:
                comparison = paired_score_interval(
                    y_test, best_predictions, baseline_predictions[test_reference[0]], metric=primary_metric,
                    split_strategy=holdout_strategy if holdout is not None else split_res.strategy_used,
                    comparisons=len(baselines), reference_name=test_reference[0], seed=self.random_seed,
                )
            all_fitted_models[best_name] = best_model
            best_model.metadata_.baseline_comparison = baselines
            best_model.metadata_.metrics[primary_metric] = round(best_test_score, 6)
            best_sklearn_pipeline = Pipeline([("model", _ChampionEstimator(best_model))])
            evaluation_done = time.perf_counter()

            # Extract mathematical equations for baselines, neural networks, and top advanced engines
            from omniforge.evaluation.equations import ModelEquationExtractor

            target_label = str(getattr(y, "name", "") or "y")
            equations_map: dict[str, dict[str, Any]] = {}
            for m_name, m_obj in all_fitted_models.items():
                try:
                    equation_inputs = validation_baseline_inputs if m_name in baseline_models else X_tr
                    equations_map[m_name] = ModelEquationExtractor.extract(
                        m_obj,
                        X_reference=equation_inputs,
                        feature_names=list(equation_inputs.columns),
                        target_name=target_label,
                    ).model_dump()
                except Exception as exc:
                    logger.debug("automl_equation_extract_skipped", model=m_name, error=str(exc))

            for row in leaderboard:
                model = all_fitted_models.get(row["model"])
                fit_features = len(model.feature_names_) if model is not None and model.feature_names_ else None
                row.setdefault("n_features", len(input_columns))  # legacy field
                row["input_features"] = len(input_columns)
                row.setdefault("fit_features", fit_features)
                row.setdefault("retained_features", None)
                if model is not None:
                    row["execution"] = _execution_details(model)
            leaderboard.sort(key=lambda row: row[primary_metric], reverse=is_clf)
            lift = None if best_bl_score is None else (
                (best_test_score - best_bl_score) if is_clf else (best_bl_score - best_test_score)
            )

        # C3 Green-AI: Pareto frontier over accepted candidates (metric × latency × carbon).
        pareto_rows = self.pareto_frontier(
            [row for row in leaderboard if row["family"] != "baseline"],
            primary_metric,
            higher_is_better=is_clf,
        )

        finished_at = time.perf_counter()
        elapsed = round(finished_at - t0, 4)
        timing = {
            "preparation_seconds": preparation_done - t0,
            "search_seconds": search_done - preparation_done,
            "champion_refit_seconds": refit_done - search_done,
            "holdout_evaluation_seconds": evaluation_done - refit_done,
            "reporting_seconds": finished_at - evaluation_done,
            "total_seconds": finished_at - t0,
        }
        logger.info(
            "automl_completed",
            best_model=best_name,
            score=round(best_test_score, 4),
            lift=round(lift, 4) if lift is not None else None,
            split_strategy=split_res.strategy_used,
            leakage_audit_passed=split_res.audit_report.passed if split_res.audit_report else True,
        )
        return AutoMLResult(
            task_type=task,
            best_model_name=best_name,
            best_model=best_model,
            best_score=round(best_test_score, 6),
            primary_metric=primary_metric,
            leaderboard=leaderboard,
            baseline_benchmarks=baselines,
            lift_over_best_baseline=round(lift, 6) if lift is not None else None,
            carbon_report=tracker.report,
            elapsed_seconds=elapsed,
            leakage_audit=split_res.audit_report,
            cv_summary=cv_summary,
            max_carbon_grams_co2e=self.max_carbon_grams_co2e,
            max_inference_latency_ms=self.max_inference_latency_ms,
            pareto_frontier=pareto_rows,
            test_indices=te_idx.copy(),
            auc_holdout=auc_holdout,
            metadata={
                "fitted_models": all_fitted_models,
                "equations": equations_map,
                "feature_names": list(X_work.columns),
                "split_strategy": split_res.strategy_used,
                "sklearn_pipeline": best_sklearn_pipeline,
                "evaluation": {
                    "timing": timing,
                    "time_budget": {
                        "seconds": self.time_budget_seconds,
                        "mode": "soft_scheduling",
                        "clock_start": "fit_entry",
                        "interrupts_inflight_fit": False,
                        "includes_final_refit_and_evaluation": False,
                        "scheduling_elapsed_seconds": search_done - t0,
                        "scheduling_overrun_seconds": max(0.0, search_done - t0 - self.time_budget_seconds),
                    },
                    "champion_execution": _execution_details(best_model),
                    "leaderboard_partition": "validation",
                    "best_score_partition": "test",
                    "validation_split_strategy": split_res.strategy_used,
                    "validation_gap": self.gap if split_res.strategy_used == "time_series" else None,
                    "cv_preprocessing_scope": "fold_training" if cv_summary else None,
                    "test_partition_source": "supplied_holdout" if holdout is not None else "internal_split",
                    "validation_score": round(best_val_score, 6),
                    "test_baseline_score": best_bl_score,
                    "validation_baseline_score": validation_reference[1] if validation_reference else None,
                    "test_baseline_name": test_reference[0] if test_reference else None,
                    "lift_comparison": comparison,
                    "baseline_comparison_status": "available" if test_reference else "unavailable",
                    "baseline_evidence": {"validation": validation_evidence, "test": test_evidence},
                    "input_columns": input_columns,
                    "n_train": len(tr_idx),
                    "n_validation": len(va_idx),
                    "n_test": len(te_idx),
                    "n_champion_fit": len(development_indices),
                },
                "cv_summary": cv_summary,
            },
        )

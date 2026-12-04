"""Shared Pydantic request schemas for OmniForge Workbench Studio routers (Studios 00..14)."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator
from pydantic_core import PydanticCustomError

from omniforge.data.splitting import SplitStrategyType
from omniforge.eda.diagnostics import EXECUTABLE_MODULES, CorrelationMethod, OutlierMethod, ParametricMode
from omniforge.eda.statistics import MultipleTestingMethod, NormalityMethod
from omniforge.models.time_series.deep_forecast import DeepForecastArchitecture


class LoadSampleReq(BaseModel):
    source_type: str = Field(default="domain", description="'benchmark' or 'domain'")
    name: str = Field(default="finance")
    n_samples: int = Field(default=600, ge=30, le=50000)


class TargetsReq(BaseModel):
    targets: list[str]


class ExclusionsReq(BaseModel):
    excluded_columns: list[str]
    reason: str = "User excluded column from analysis"


class SplitLockReq(BaseModel):
    strategy: SplitStrategyType = "auto"
    test_size: float = Field(default=0.2, ge=0.05, le=0.5)
    cv_folds: int = Field(default=5, ge=2, le=10)
    time_col: str | None = None
    group_col: str | None = None
    target_col: str | None = None
    gap: int = 0


class CleanReq(BaseModel):
    mode: str = Field(default="custom", description="'auto', 'complete', or 'custom'")
    impute_numeric: str = "median"
    impute_categorical: str = "most_frequent"
    constant_fill_numeric: float = 0.0
    constant_fill_categorical: str = "MISSING"
    rare_category_threshold: float = Field(default=0.0, ge=0.0, le=0.5)
    drop_duplicates: bool = True
    handle_outliers: str = "flag"
    outlier_method: str = "iqr"
    outlier_threshold: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    contamination: float = Field(default=0.05, gt=0.0, lt=0.5)
    standardize_missing_tokens: bool = True
    clean_strings: bool = True
    lowercase_strings: bool = False
    strip_html: bool = True
    infer_types: bool = True
    percentage_units: dict[str, Literal["fraction", "percentage_points"]] = Field(default_factory=dict)
    drop_high_missing_cols: bool = True
    missing_col_threshold: float = Field(default=0.90, ge=0.2, le=1.0)
    add_missing_indicators: bool = False
    drop_constant_columns: bool = False
    standardize_column_names: bool = False
    preview_only: bool = False


class SQLInspectReq(BaseModel):
    connection_url: str


class SQLLoadReq(BaseModel):
    connection_url: str
    table_name: str | None = None
    query: str | None = None
    limit: int = Field(default=50000, ge=10, le=250000)


class AccessInspectReq(BaseModel):
    file_path: str


class AccessLoadReq(BaseModel):
    file_path: str
    table_name: str
    limit: int = Field(default=50000, ge=10, le=250000)


class ClusterReq(BaseModel):
    mode: str = Field(default="custom", description="'auto', 'complete', or 'custom'")
    algorithm: str = "kmeans"
    algorithms: list[str] = Field(default_factory=list)
    n_clusters: int = Field(default=4, ge=2, le=20)
    run_auto_k: bool = True
    k_min: int = 2
    k_max: int = 8
    scaler: str = "standard"
    linkage: str = "ward"
    features: list[str] | None = None
    feature_weights: dict[str, float] = Field(default_factory=dict)


class ClusterCommitReq(BaseModel):
    mode: Literal["attach", "remove_clusters"] = "attach"
    preview_id: str | None = Field(default=None, min_length=32, max_length=32)
    remove_cluster_ids: list[int] = Field(default_factory=list)
    attach_cluster_id: bool = False


class AnomalyReq(BaseModel):
    mode: str = Field(default="custom", description="'auto', 'complete', or 'custom'")
    method: str = "isolation_forest"
    methods: list[str] = Field(default_factory=list)
    contamination: float = Field(default=0.05, ge=0.005, le=0.45)
    features: list[str] | None = None


class AnomalyCommitReq(BaseModel):
    mode: Literal["attach", "remove_anomalies"] = "attach"
    preview_id: str | None = Field(default=None, min_length=32, max_length=32)


class MiningReq(BaseModel):
    mode: str = Field(default="complete", description="'auto', 'complete', or 'custom'")
    tasks: list[str] = Field(default_factory=lambda: ["association_rules", "subgroups", "manifold"])
    manifold_method: str = "pca"
    min_support: float = Field(default=0.08, ge=0.01, le=0.9)
    min_confidence: float = Field(default=0.55, ge=0.1, le=1.0)
    min_lift: float = Field(default=1.1, ge=0.5, le=20.0)
    color_col: str | None = None
    target: str | None = None
    positive_category: str | int | float | bool | None = None


class AdvancedMiningReq(BaseModel):
    positive_category: str | int | float | bool | None = None


class DiagnosticsReq(BaseModel):
    time_col: str | None = None
    baseline_significant_only: bool = False
    ignored_columns: list[str] = Field(default_factory=list)
    mode: Literal["all", "complete", "auto", "custom"] = "all"
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=0.9999)
    fdr_method: MultipleTestingMethod = "fdr_bh"
    parametric_mode: ParametricMode = "auto"
    normality_method: NormalityMethod = "auto"
    correlation_method: CorrelationMethod = "auto"
    outlier_method: OutlierMethod = "iqr"
    vif_threshold: float = Field(default=5.0, ge=1.5, le=50.0)
    risk_tail_alpha: float = Field(default=0.05, gt=0.001, lt=0.5)
    holdout_ratio: float = Field(default=0.20, ge=0.10, le=0.45)
    selected_modules: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_module_selection(self) -> Self:
        # Native Pydantic errors keep cross-field request failures as HTTP 422.
        if self.mode == "custom" and not self.selected_modules:
            raise PydanticCustomError("missing_diagnostic_modules", "Custom mode requires at least one executable module.")
        if self.mode != "custom" and self.selected_modules:
            raise PydanticCustomError("unexpected_diagnostic_modules", "Select modules only in custom mode.")
        if set(self.selected_modules) - EXECUTABLE_MODULES.keys():
            raise PydanticCustomError("invalid_diagnostic_module", "Unknown or non-executable diagnostic module; consult the diagnostics catalog.")
        if len(set(self.selected_modules)) != len(self.selected_modules):
            raise PydanticCustomError("duplicate_diagnostic_modules", "Diagnostic modules must not be repeated.")
        return self


class HypothesisReq(BaseModel):
    mode: Literal["custom", "auto", "complete"] = "custom"
    test_type: str = "welch_t"
    col_a: str | None = None
    col_b: str | None = None
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class FeatureEngReq(BaseModel):
    mode: str = "custom"  # custom | auto | complete
    polynomial_degree: int = 2
    add_interactions: bool = True
    add_polynomials: bool = False
    correct_skew: bool = True
    add_datetime_features: bool = True
    commit: bool = True


class FeatureSelReq(BaseModel):
    apply_to_run: bool = False
    significant_only: bool = False
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)

    @model_validator(mode="after")
    def validate_commit_scope(self) -> Self:
        if self.commit and self.apply_to_run:
            raise PydanticCustomError("conflicting_feature_scopes", "Choose either a session commit or a non-mutating model-run scope.")
        return self

    mode: str = "custom"  # custom | auto | complete
    method: str = "mutual_info"
    top_k: int = Field(default=10, ge=1)
    target: str | None = None
    commit: bool = False


class AutoMLRunReq(BaseModel):
    prepared_selection_id: str | None = Field(default=None, min_length=1, max_length=64)
    ignored_columns: list[str] = Field(default_factory=list)
    target: str | None = None
    backend: str = "omniforge_native"
    time_budget_seconds: float = Field(default=30.0, ge=5.0, le=3600.0)
    cv_folds: int = Field(default=3, ge=2, le=10)
    async_job: bool = False
    # C3 Green-AI budgets: None means unconstrained (backward compatible).
    max_carbon_grams_co2e: float | None = Field(default=None, ge=0.0)
    max_inference_latency_ms: float | None = Field(default=None, ge=0.0)


class DeepBenchReq(BaseModel):
    ignored_columns: list[str] = Field(default_factory=list)
    target: str | None = None
    architectures: list[str] = Field(
        default_factory=lambda: ["ft_transformer", "tabnet", "resnet_tabular", "mlp", "cnn1d", "gnn_gcn"]
    )
    epochs: int = Field(default=25, ge=5, le=120)
    max_rows: int = Field(default=2500, ge=100, le=15000)


class SinglePredictReq(BaseModel):
    record: dict[str, Any]


class ExplainReq(BaseModel):
    row_index: int = 0
    feature_for_pdp: str | None = None
    class_label: str | int | float | bool | None = None


class FairnessReq(BaseModel):
    sensitive_col: str
    cluster_col: str | None = None


class ForecastReq(BaseModel):
    target_col: str
    time_col: str | None = None
    order: Literal["row_order", "time_column"] | None = None
    horizon: int = Field(default=14, ge=3, le=120)
    deep_arch: DeepForecastArchitecture = "nbeats"
    epochs: int = Field(default=30, ge=5, le=120)
    confidence_level: float = Field(default=0.95, gt=0, lt=1)
    interval_calibration_origins: int = Field(default=0, ge=0, le=40)
    interval_evaluation_origins: int = Field(default=1, ge=1, le=12)

    @model_validator(mode="after")
    def validate_clock(self) -> Self:
        if (not self.time_col and self.order != "row_order") or (self.time_col and self.order == "row_order"):
            raise PydanticCustomError("invalid_forecast_clock", "Select a time column or explicitly choose row order.")
        return self


class CausalReq(BaseModel):
    treatment_col: str
    outcome_col: str
    confounders: list[str] | None = None
    method: str = "aipw"
    instrument_col: str | None = None
    post_col: str | None = None
    cluster_col: str | None = None


class OptimizeReq(BaseModel):
    asset_cols: list[str] = Field(min_length=2)
    input_mode: Literal["prices", "returns"]
    order: Literal["row_order", "time_column"]
    time_col: str | None = None
    input_return_unit: Literal["fraction", "percent"] | None = None
    covariance_estimator: Literal["sample_covariance", "ledoit_wolf"] = "sample_covariance"
    risk_aversion: float = Field(default=2.0, ge=0.0, allow_inf_nan=False)


class SimulateReq(BaseModel):
    target_col: str
    n_simulations: int = Field(default=2000, ge=200, le=25000)
    horizon_steps: int = Field(default=12, ge=1, le=120)
    seed: int = Field(default=42, ge=0, le=4294967295)


class NLPReq(BaseModel):
    task: str = "overview"
    text_col: str | None = None
    custom_texts: list[str] = Field(default_factory=list)
    candidate_labels: list[str] = Field(default_factory=list)
    question: str = ""
    context: str = ""
    query: str = ""
    aspects: list[str] = Field(default_factory=list)
    n_topics: int = Field(default=4, ge=2, le=20)
    n_clusters: int = Field(default=3, ge=2, le=20)
    use_pretrained: bool = False


class GraphReq(BaseModel):
    link_time_col: str | None = None
    source_col: str | None = None
    target_col: str | None = None
    link_method: str = "ensemble_rrf"
    run_supervised: bool = True
    run_neural_gae: bool = True
    edge_operator: str = "hadamard"
    top_k: int = Field(default=12, ge=1, le=50)


class RecommendReq(BaseModel):
    user_col: str | None = None
    item_col: str | None = None
    rating_col: str | None = None
    user_id: str | None = None
    top_k: int = Field(default=12, ge=1, le=25)


class SurvivalReq(BaseModel):
    duration_col: str | None = None
    event_col: str | None = None


class DAGRunReq(BaseModel):
    stages: list[Literal["quality", "clean", "eda", "features", "automl"]] = Field(
        default=["quality", "clean", "eda", "features", "automl"], min_length=1,
    )
    target: str | None = None


class DriftReq(BaseModel):
    split_ratio: float = Field(default=0.5, ge=0.2, le=0.8)


class RegisterModelReq(BaseModel):
    model_name: str = "omniforge_champion"
    stage: str = "Staging"
    owner: str = ""
    intended_use: str = ""
    approved_domains: list[str] = Field(default_factory=list)
    risk_tier: str = "medium"
    override_reason: str | None = None


class PromoteModelReq(BaseModel):
    model_name: str
    version: int
    stage: str
    override_reason: str | None = None


class RollbackModelReq(BaseModel):
    model_name: str
    reason: str = "Automated or operator-initiated SLA degradation rollback"


class ReportCompileReq(BaseModel):
    title: str = "OmniForge Executive Analytics Report"
    author: str = "OmniForge Enterprise"
    selected_sections: list[str] | None = None
    include_charts: bool = True
    include_tables: bool = True
    include_dataset_appendix: bool = True
    max_table_rows: int = Field(default=100, ge=10, le=500)


class SupervisoryQuickTrainReq(BaseModel):
    method: Literal[
        "ridge", "logistic", "decision_stump", "random_forest", "gradient_boosting", "gam_spline",
        "nadaraya_watson", "tabnet", "resnet_tabular", "ft_transformer", "mlp",
    ] = "ridge"
    target: str | None = None
    epochs: int = Field(default=15, ge=5, le=100)

    @model_validator(mode="before")
    @classmethod
    def normalize_method(cls, values: Any) -> Any:
        if isinstance(values, dict) and isinstance(values.get("method"), str):
            return {**values, "method": values["method"].strip().lower()}
        return values


class SupervisoryTolBase(BaseModel):
    model_id: str | None = None
    baseline_model_id: str | None = None
    actual_col: str | None = None
    id_col: str | None = None
    max_pct_error: float = Field(default=10.0, ge=0.1, le=500.0)
    max_abs_error: float | None = None
    max_sigma_z: float = Field(default=3.0, ge=0.5, le=10.0)
    baseline_ratio_min: float = Field(default=0.85, ge=0.01, le=2.0)
    baseline_ratio_max: float = Field(default=1.15, ge=0.1, le=10.0)
    warning_fraction: float = Field(default=0.75, ge=0.2, le=0.99)
    max_batch_breach_rate_pct: float = Field(default=5.0, ge=0.0, le=100.0)
    min_classification_accuracy_pct: float = Field(default=85.0, ge=10.0, le=100.0)


class SupervisorySQLReq(SupervisoryTolBase):
    connection_url: str
    table_name: str | None = None
    query: str | None = None
    limit: int = Field(default=10000, ge=5, le=100000)


class SupervisoryAccessReq(SupervisoryTolBase):
    file_path: str
    table_name: str
    limit: int = Field(default=10000, ge=5, le=100000)


class SupervisoryDemoReq(SupervisoryTolBase):
    n_rows: int = Field(default=80, ge=15, le=500)
    inject_fault_pct: float = Field(default=10.0, ge=0.0, le=50.0)
    noise_scale: float = Field(default=0.04, ge=0.0, le=1.0)


class SupervisorySingleReq(SupervisoryTolBase):
    record: dict[str, Any]
    actual_value: Any | None = None


class CopilotReq(BaseModel):
    message: str


# --------------------------------------------------------------------------- Phase 6 (v4.0.0) schemas


class TwinControlReq(BaseModel):
    """Closed-loop digital twin MPC control request (C7)."""

    n_x: Literal[2] = Field(default=2, description="State dimension of the default double-integrator twin.")
    n_u: Literal[1] = Field(default=1, description="Control dimension of the default double-integrator twin.")
    horizon: int = Field(default=10, ge=1, le=100, description="MPC receding horizon H.")
    n_steps: int = Field(default=8, ge=1, le=500, description="Closed-loop steps to apply.")
    dt: float = Field(default=1.0, gt=0.0, le=3600.0, description="Sampling period.")
    state_mode: Literal["reset", "resume"] = Field(default="reset", description="Start a fresh twin or resume the last compatible run.")
    setpoint: list[float] | None = Field(default=None, description="One finite setpoint value per state component.")
    u_min: list[float] | None = Field(default=None)
    u_max: list[float] | None = Field(default=None)
    x_min: list[float] | None = Field(default=None)
    x_max: list[float] | None = Field(default=None)
    Q_diag: list[float] | None = Field(default=None, description="State cost diagonal (length n_x).")
    R_diag: list[float] | None = Field(default=None, description="Control cost diagonal (length n_u).")
    measurements: list[list[float]] | None = Field(default=None, description="Per-step measurements (n_steps x n_x).")


class RootCauseReq(BaseModel):
    """Causal drift root-cause analysis request (C5)."""

    reference_dataset: str = Field(default="reference_dataset", description="Copilot/workbench dataset name for reference.")
    current_dataset: str = Field(default="current_dataset", description="Copilot/workbench dataset name for current.")
    target_col: str | None = None
    time_col: str | None = None
    psi_warning: float = Field(default=0.10, ge=0.0, le=1.0)
    psi_critical: float = Field(default=0.25, ge=0.0, le=1.0)
    max_cond_set_size: int = Field(default=2, ge=0, le=4)


class CopilotToolExecReq(BaseModel):
    """Direct Copilot tool execution request (C4 air-gapped deterministic tools)."""

    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class NonParametricRunReq(BaseModel):
    ignored_columns: list[str] = Field(default_factory=list)
    target: str | None = None
    cv_folds: int = Field(default=5, ge=2, le=10)
    models: list[str] | None = None
    n_knots: int = Field(default=5, ge=3, le=12)
    spline_degree: int = Field(default=3, ge=1, le=3)
    bandwidth: float | None = Field(default=None, gt=0.0)
    n_neighbors: int = Field(default=11, ge=3, le=51)
    rbf_gamma: float | None = Field(default=None, gt=0.0)
    include_parametric_ref: bool = True


def wb_cache_and_respond(
    state: dict[str, Any],
    sid: str,
    cache_key: str,
    body: dict[str, Any],
    *,
    include_state: bool = True,
) -> dict[str, Any]:
    """Typed wrapper around ``workbench._cache_and_respond`` for strict mypy studio routers."""
    from omniforge.api import workbench as wb

    out: dict[str, Any] = wb._cache_and_respond(state, sid, cache_key, body, include_state=include_state)
    return out


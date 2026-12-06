/**
 * Typed contracts for the JSON payloads the workbench API returns to each studio.
 *
 * Every field is optional on purpose: these describe *server responses* (untrusted
 * at the type level) and the studios reuse a payload for both the dry-run preview
 * and the committed result, where only a subset of keys is present. Components
 * therefore stay total without pretending a key always exists.
 *
 * Keep this file in sync with `src/omniforge/api/workbench.py` whenever an endpoint
 * adds/renames a key — a missing key here only degrades a view, but a renamed one
 * silently renders blanks.
 */
import type { ScatterPayload, WorkspaceState } from './types';

/** Any JSON object (rows/tables we only ever hand to `<SimpleTable>`). */
export type JsonRow = Record<string, unknown>;

/** `{ "state": <WorkspaceState> }` — envelope used by most mutating endpoints. */
export interface StateEnvelope {
  state: WorkspaceState;
}

// ---------------------------------------------------------------------------
// Studio 01 — Ingestion, intake audit, cleaning
// ---------------------------------------------------------------------------

export interface RelationshipMeasure {
  pearson?: number | null;
  spearman?: number | null;
  dcor?: number | null;
  cramers_v?: number | null;
  eta_squared?: number | null;
  association_metric?: 'pearson' | 'distance_correlation' | 'cramers_v_bias_corrected' | 'eta_squared' | null;
  association_value?: number | null;
  n_complete?: number;
  n_used?: number;
  dcor_n?: number;
  relationship_type: string;
  reason?: string | null;
  dcor_reason?: string | null;
}

export interface RelationshipResponse {
  pairs: (RelationshipMeasure & { feature_a: string; feature_b: string })[];
  target_relationships?: (RelationshipMeasure & { feature: string; target: string })[];
  unresolved_number_columns?: string[];
  scope?: {
    columns_considered: string[];
    columns_omitted: string[];
    pairs_considered: number;
    pairs_returned: number;
    target_pairs_considered: number;
    target_pairs_returned: number;
    min_pair_rows: number;
    distance_correlation_cap: number;
    distance_correlation_selection: string;
  };
  correlation_matrix?: { columns?: string[]; values?: (number | null)[][]; n_complete?: number[][] };
}

export interface TableInfo {
  name: string;
  row_count?: number;
}

export interface SQLInspectResponse {
  connection_url?: string;
  db_path?: string;
  tables?: TableInfo[];
}

export interface ExcelSheetsResponse {
  sheets?: string[];
}

export interface IntakeAuditPayload {
  quality_grade?: string;
  defect_counts?: { total?: number; critical?: number; high?: number; medium?: number; low?: number };
}

export interface IngestResponse extends StateEnvelope {
  elapsed_seconds?: number;
  intake_audit?: IntakeAuditPayload | null;
  format_audit?: JsonRow | null;
}

export interface NumberParsePreview {
  rows: number;
  columns: number;
  number_parsing: {
    column: string;
    status: 'parsed' | 'preserved_text';
    unresolved_count: number;
    reason: string | null;
    samples: { original: string; parsed: number | null }[];
  }[];
}

export interface CleaningReport {
  percentage_policies?: Record<string, string>;
  rare_category_grouping?: Record<string, {
    threshold: number; bucket: string; training_observed_rows: number; training_rare_levels: number;
    grouped_rows: number; unseen_rows: number;
  }>;
  outlier_policy?: { method: string; action: string; requested_action?: string; parameters: Record<string, number> };
  requested_numeric_imputation?: string | null;
  numeric_imputation_by_column?: Record<string, Record<string, number>>;
  rows_before?: number;
  rows_after?: number;
  cols_before?: number;
  cols_after?: number;
  missing_before?: number;
  missing_after?: number;
  mode_used?: string;
  [key: string]: unknown;
}

export interface CleanResponse extends StateEnvelope {
  cleaning_report?: CleaningReport;
}

export interface QualityDimensionScores {
  overall_score?: number;
  dimensions?: Record<string, number | null>;
  column_scores?: JsonRow[];
  reference_matched_rows?: number | null;
  reference_comparisons?: number;
  reference_key_columns?: string[];
}

export interface QualityResponse extends StateEnvelope {
  quality?: QualityDimensionScores;
  format_audit?: JsonRow | null;
}

export interface SampleCatalogItem {
  name: string;
  display_name?: string;
  filename?: string;
  size_mb?: number;
  [key: string]: unknown;
}

export interface SampleCatalogResponse {
  benchmarks?: SampleCatalogItem[];
  domains?: SampleCatalogItem[];
}

export interface DeletedLogResponse {
  log?: JsonRow[];
}

// ---------------------------------------------------------------------------
// Studio 02 — Clustering, anomaly, data mining
// ---------------------------------------------------------------------------

export interface ClusterChoice {
  cluster_id: number;
  label: string;
  count: number;
  pct?: number;
  is_noise?: boolean;
}

export interface ClusterAlgorithmScore extends JsonRow {
  algorithm?: string;
}

export interface ClusteringResponse extends StateEnvelope {
  algorithm?: string;
  mode?: string;
  n_clusters?: number;
  noise_count?: number;
  preview_id?: string;
  historical?: boolean;
  active_rows?: number;
  scored_rows?: number;
  scored_train_rows?: number;
  scored_test_rows?: number;
  unscored_rows?: number;
  metrics?: Record<string, number | null>;
  validation_evidence?: {
    fit_rows: number;
    assigned_rows: number;
    assigned_coverage: number;
    silhouette_rows: number;
    rank_eligible: boolean;
    unavailable_reason?: string | null;
  };
  geometry?: {
    numeric_scaler: string;
    categorical_features: string[];
    feature_weights: Record<string, number>;
  };
  ranking?: {
    cohort: 'locked_training_rows' | 'full_fit_rows';
    status: 'ranked_preview' | 'unranked_preview';
  };
  cluster_choices?: ClusterChoice[];
  cluster_profiles?: JsonRow[];
  algorithm_benchmark?: ClusterAlgorithmScore[];
  auto_k_curve?: JsonRow[];
  scatter?: ScatterPayload | null;
  scatter_error?: string | null;
  committed_action?: string;
  provenance?: string | JsonRow;
}

export interface ClusteringCommitResponse extends StateEnvelope {
  action?: string;
  rows_before?: number;
  rows_after?: number;
  rows_removed?: number;
  remaining_cluster_choices?: ClusterChoice[];
  result?: Omit<ClusteringResponse, 'state'> | null;
}

export interface AnomalyResponse extends StateEnvelope {
  method?: string;
  mode?: string;
  n_anomalies?: number;
  preview_id?: string;
  historical?: boolean;
  active_eligible_anomalies?: number;
  active_rows?: number;
  raw_rows?: number;
  scored_raw_rows?: number;
  scored_active_rows?: number;
  unscored_active_rows?: number;
  removed_raw_anomalies?: number;
  anomaly_rate_pct?: number;
  contamination?: number;
  detector_comparison?: JsonRow[];
  top_anomalies?: JsonRow[];
  scatter?: ScatterPayload;
  x_axis?: string;
  y_axis?: string;
  committed_action?: string;
  committed_mode?: string;
  provenance?: string | JsonRow;
}

export interface AnomalyCommitResponse extends StateEnvelope {
  action?: string;
  rows_before?: number;
  rows_after?: number;
  rows_removed?: number;
  result?: Omit<AnomalyResponse, 'state'> | null;
}

export interface ManifoldPayload {
  method?: string;
  scatter?: ScatterPayload;
  total_explained_pct?: number | null;
  explained_variance_pct?: number[];
  x_label?: string;
  y_label?: string;
  error?: string;
  // Older project archives may contain ratios instead of percentages.
  explained_variance_ratio?: number[];
  [key: string]: unknown;
}

export interface MiningComponentStatus {
  status: 'completed' | 'unavailable' | 'partial' | 'failed';
  message?: string;
}

export interface MiningResponse extends StateEnvelope {
  component_status?: Record<string, MiningComponentStatus>;
  target?: string | null;
  tasks_executed?: string[];
  association_rules?: { rules?: JsonRow[] } | null;
  subgroups?: SubgroupEvidence & { subgroups?: JsonRow[] } | null;
  manifold?: ManifoldPayload | null;
}

interface SubgroupEvidence {
  status?: 'available' | 'unavailable';
  reason?: string | null;
  metric_label?: string | null;
  eligible_target_rows?: number;
  source_rows?: number;
}

export interface AdvancedMiningResult {
  component_status?: Record<string, MiningComponentStatus>;
  target?: string | null;
  beam_subgroups?: unknown;
  cluster_stability_ari?: unknown;
  hopkins_clustering_tendency?: unknown;
  distance_correlation?: unknown;
  analysis_scope?: {
    beam_search?: SubgroupEvidence;
    distance_correlation?: { predictor_status?: Record<string, MiningComponentStatus> };
  };
}

export interface AdvancedMiningResponse extends AdvancedMiningResult, StateEnvelope {}

// ---------------------------------------------------------------------------
// Studio 03 — Universal diagnostics & risk
// ---------------------------------------------------------------------------

export interface RiskAssessment {
  structural_risk_index?: number | null;
  risk_band?: string | null;
  tail_risk_table?: JsonRow[];
  [key: string]: unknown;
}

export interface MarginalFeatureScreen {
  alpha: number;
  retained: string[];
  excluded: string[];
  not_evaluable: string[];
  absolute_pearson_threshold?: number;
  correlated_with?: Record<string, { kept: string; absolute_correlation: number }>;
}

export interface DiagnosticsReport {
  criteria?: { vif_threshold?: number };
  vif_scores?: Record<string, number | null>;
  vif_diagnostics?: Record<string, { status: string; value: number | null; reason: string | null; n_complete: number }>;
  inference_scope?: { purpose: string; description: string } | null;
  n_scanned?: number;
  sampled_from?: number;
  columns_skipped?: Record<string, string[]>;
  correction_family?: { id: string | null; method: string; n_evaluable: number } | null;
  total_tests?: number;
  significant_tests?: number;
  hypothesis_ledger?: JsonRow[];
  risk_assessment?: RiskAssessment | null;
  module_status?: Record<string, string>;
  baseline_feature_cols?: Record<string, string[]>;
  baseline_feature_screen?: Record<string, MarginalFeatureScreen>;
  baseline_evidence?: Record<string, Record<string, { status: string; role: string; error?: string }>>;
  baseline_equations?: Record<string, unknown[] | Record<string, unknown>>;
  [key: string]: unknown;
}

export interface DiagnosticsResponse extends StateEnvelope {
  report?: DiagnosticsReport;
}

// ---------------------------------------------------------------------------
// Studio 04 — Automated EDA & hypothesis lab
// ---------------------------------------------------------------------------

export interface EDAResponse extends StateEnvelope {
  n_rows_analyzed?: number;
  n_rows_available?: number;
  row_cap?: number;
  insights?: (string | JsonRow)[];
  distributions?: { column?: unknown; mean?: unknown; std?: unknown; bins?: { label?: unknown; count?: unknown }[] }[];
  categorical_distributions?: { column?: string; unique_count?: number; top_values?: { label?: string; count?: number }[] }[];
  missing_bars?: { column?: string; missing_pct?: number; [key: string]: unknown }[];
  number_format_review?: string[];
  correlation_matrix?: { columns?: string[]; values?: (number | null)[][] } | null;
  extra_table?: JsonRow[] | null;
  sampled?: boolean;
}

export interface HypothesisSingleResult {
  mode?: string;
  test_name?: string;
  statistic?: number | null;
  p_value?: number | null;
  evaluable?: boolean;
  significant?: boolean;
  alpha?: number;
  interpretation?: string;
  sample_disclosure?: string;
  extra_table?: JsonRow[] | null;
  [key: string]: unknown;
}

export interface HypothesisResponse extends StateEnvelope {
  mode?: string;
  result?: HypothesisSingleResult;
  battery?: JsonRow[];
  skipped?: JsonRow[];
  total_tests?: number;
  significant_tests?: number;
  decision_policy?: string;
}

// ---------------------------------------------------------------------------
// Studio 05 — Feature engineering & selection
// ---------------------------------------------------------------------------

export interface EngineerResponse extends StateEnvelope {
  mode?: string;
  new_features?: string[];
  n_created?: number;
}

export interface FeatureRanking extends JsonRow {
  feature: string;
  score: number | null;
  normalized_score?: number;
  score_status?: 'perfect_separation' | 'finite';
  selected?: boolean;
}

export interface SelectionResponse extends StateEnvelope {
  significance_screen?: MarginalFeatureScreen | null;
  selected_source_columns?: string[];
  fit_scope?: 'train_only' | 'full_frame';
  run_scope?: { ignored_columns: string[] } | null;
  run_scope_id?: string | null;
  run_scope_target?: string | null;
  committed?: boolean;
  mode?: string;
  rankings?: FeatureRanking[];
  selected_features?: string[];
  method_breakdown?: JsonRow[];
}

// ---------------------------------------------------------------------------
// Studio 06 — AutoML, deep learning, predictions
// ---------------------------------------------------------------------------

export interface BackendInfo extends JsonRow {
  id: string;
  name: string;
  description?: string;
  category?: string;
  available?: boolean;
  version?: string;
  notes?: string;
  native_equivalent?: string;
}

export interface BackendsResponse {
  automl_backends?: BackendInfo[];
}

export interface EquationPayload {
  model_name?: string;
  target_name?: string;
  equation_text?: string;
  formula_plain?: string;
  [key: string]: unknown;
}

export interface AutoMLResponse extends StateEnvelope {
  target?: string;
  best_model_name?: string;
  best_score?: number;
  baseline_score?: number | null;
  baseline_name?: string | null;
  lift_over_baseline?: number | null;
  lift_comparison?: { status: string; reason?: string; ci_lower?: number; ci_upper?: number };
  primary_metric?: string;
  backend_used?: string;
  fallback_reason?: string | null;
  elapsed_seconds?: number;
  leaderboard?: JsonRow[];
  equation?: EquationPayload | null;
  metadata?: {
    evaluation?: {
      leaderboard_partition?: string;
      candidate_scores_backend_specific?: boolean;
      best_score_partition?: string;
      n_test?: number;
    };
  };
}

export interface NonParametricResponse extends StateEnvelope {
  best_model_name?: string;
  best_nonparametric_score?: number | null;
  parametric_reference_score?: number | null;
  parametric_reference_status?: 'available' | 'unavailable';
  comparison_status?: 'available' | 'unavailable';
  lift_vs_parametric?: number | null;
  cv_lift_heuristic_threshold?: number;
  nonparametric_outperforms_parametric?: boolean | null;
  primary_metric?: string;
  target?: string;
  task_type?: string;
  verdict?: string;
  elapsed_seconds?: number;
  leaderboard?: JsonRow[];
  equations?: EquationPayload[];
  spline_components?: JsonRow[] | null;
}

export interface DeepLearningResponse extends StateEnvelope {
  metric?: string;
  evaluation?: { n_test?: number };
  selection?: {
    leaderboard_partition: string;
    n_fit: number;
    n_validation: number;
    n_gap: number;
    selected_model: string | null;
    reference_model: string | null;
    holdout_score: number | null;
    reference_holdout_score: number | null;
    holdout_lift: number | null;
  };
  results?: JsonRow[];
  feature_importances?: Record<string, { feature: string; importance: number }[]>;
  [key: string]: unknown;
}

export interface SinglePredictionResponse {
  model?: string;
  prediction?: number | string | boolean | null;
  probabilities?: number[] | null;
  probability_classes?: (number | string | boolean)[] | null;
  probability_error?: string | null;
  [key: string]: unknown;
}

export interface BatchPredictionResponse {
  n_rows?: number;
  preview?: JsonRow[];
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// Studio 07 — Responsible AI
// ---------------------------------------------------------------------------

export interface ExplainResponse {
  global_importance?: Record<string, number | { importance_mean?: number | null; importance_std?: number | null }> | null;
  global_importance_metric?: 'accuracy' | 'r2';
  global_importance_error?: string | null;
  local_explanation?: JsonRow | JsonRow[] | null;
  pdp?: { feature?: string; grid?: number[]; pdp_mean?: number[]; pdp_std?: number[]; [key: string]: unknown } | JsonRow[] | null;
  pdp_feature?: string | null;
  explanation_error?: string | null;
  explanation_response?: 'class_probability' | 'numeric_prediction';
  explanation_class?: number | string | boolean | null;
  row_index?: number;
  heldout_rows?: number;
  [key: string]: unknown;
}

export interface FairnessReportPayload {
  assessed_row_count?: number | null;
  invalid_prediction_count?: number;
  invalid_label_count?: number;
  sensitive_column?: string;
  protected_attribute?: string;
  demographic_parity_diff?: number;
  demographic_parity_difference?: number;
  disparate_impact_ratio?: number;
  equal_opportunity_diff?: number;
  equal_opportunity_difference?: number;
  group_metrics?: Record<string, JsonRow>;
  assessment_status?: 'insufficient_evidence' | 'threshold_failed' | 'thresholds_met' | null;
  cluster_attribute?: string | null;
  n_clusters?: number | null;
  demographic_parity_ci_95?: [number, number] | null;
  violations?: string[];
  groups?: JsonRow[];
  [key: string]: unknown;
}

export interface FairnessResponse {
  fairness?: FairnessReportPayload;
  model_card_markdown?: string;
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// Studio 08 — Forecast, causal, optimization, simulation
// ---------------------------------------------------------------------------

export interface ForecastPoint {
  step: number | null;
  yhat: number | null;
  yhat_lower?: number | null;
  yhat_upper?: number | null;
  [key: string]: unknown;
}

export interface ForecastHistoryPoint {
  step: number | null;
  actual: number | null;
  [key: string]: unknown;
}

interface ForecastSummaryMetrics {
  mae: number | null;
  coverage: number | null;
  mean_width: number | null;
}

interface ForecastPairedMetrics {
  paired_observed_outcomes: number;
  paired_interval_outcomes: number;
  classical: ForecastSummaryMetrics;
  deep: ForecastSummaryMetrics;
}

export interface ForecastResponse extends StateEnvelope {
  history?: ForecastHistoryPoint[];
  deep_arch?: string;
  deep_forecast?: ForecastPoint[];
  deep_execution?: { requested_architecture: string; executed_architecture: string; backend: string; fallback_reason: string | null };
  deep_intervals?: {
    nominal_level: number;
    quantile_levels: number[] | null;
    model_refit_after_calibration: boolean;
    by_lead: Array<{ lead: number; method: string; calibration_outcomes: number; required_rank: number; calibration_status: string }>;
  };
  time_axis?: { kind: string; column: string | null; cadence: string | null; rows_available: number; rows_used: number };
  comparison?: Partial<ForecastPairedMetrics> & {
    status: string;
    selection_end_position: number;
    evaluation_start_position: number | null;
    requested_origins: number;
    scored_origins: number;
    by_lead?: Array<ForecastPairedMetrics & { lead: number }>;
  };
  classical_summary?: {
    champion_model?: string;
    forecast?: ForecastPoint[];
    metadata?: {
      champion_native_interval?: { method: string; coverage_guaranteed: false; horizon_scaling: string } | null;
      champion_interval_calibration?: {
        status: string;
        nominal_level: number;
        evaluation?: {
          observed_outcomes: number;
          calibrated_coverage: number | null;
          scored_origins?: number;
          requested_origins?: number;
          native_coverage_count?: number;
          native_coverage?: number | null;
          paired_calibrated_coverage?: number | null;
          by_lead?: Array<{
            lead: number;
            observed_outcomes: number;
            calibrated_coverage: number | null;
            native_coverage: number | null;
            native_coverage_count: number;
            paired_calibrated_coverage: number | null;
          }>;
        } | null;
      };
    };
  } | null;
  [key: string]: unknown;
}

export interface CausalPayload {
  study_design?: {
    scope: string;
    method: string;
    roles: Record<string, string>;
    adjustment: 'explicit' | 'explicit_empty' | 'not_applicable';
    adjustment_columns: string[];
  };
  sample_accounting?: {
    n_input: number;
    n_complete: number;
    n_excluded_missing: number;
  };
  identification_assumptions?: string[];
  details?: {
    sample_accounting?: CausalPayload['sample_accounting'];
    identification_assumptions?: string[];
    nuisance_fit_scope?: 'cross_fitted_complete_cases' | 'in_sample_complete_cases';
    treatment_contract?: {
      estimated_propensity_overlap?: { status: string; n_outside_common_support?: number } | null;
    };
  };
  [key: string]: unknown;
}

export interface OptimizationPayload {
  return_estimation?: {
    asset_columns: string[];
    input_mode: 'prices' | 'returns';
    input_return_unit: 'fraction' | 'percent' | null;
    n_intervals: number;
    n_candidate_intervals: number;
    n_invalid_intervals: number;
    n_irregular_intervals: number;
    time_column: string | null;
    cadence: string | null;
    used_time_start: string | number | null;
    used_time_end: string | number | null;
    covariance_method: string;
  };
  [key: string]: unknown;
}

export interface SimulationPayload {
  n_simulations?: number;
  var_95?: number;
  cvar_95?: number;
  scenario?: {
    target_column: string;
    horizon_steps: number;
    seed: number;
    n_used_rows: number;
    n_source_rows: number;
    base_mean: number;
    base_std: number;
    drift_std: number;
    sampling: string;
    tail_interpretation: string;
  };
  [key: string]: unknown;
}

export interface CausalResponse extends StateEnvelope {
  causal?: CausalPayload;
  [key: string]: unknown;
}

export interface OptimizeResponse extends StateEnvelope {
  optimization?: OptimizationPayload;
  [key: string]: unknown;
}

export interface SimulateResponse extends StateEnvelope {
  simulation?: SimulationPayload;
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// Studio 09 — Specialized AI (NLP / Vision / Graph / Recommend / Survival)
// ---------------------------------------------------------------------------

export interface NLPResponse extends StateEnvelope {
  input_scope?: { source: string; observed_documents: number; document_limit: number; excluded_by_limit: number };
  task_evidence?: Record<string, { status: string; reason: string | null; executed_backends: string[]; pretrained_weights_loaded: boolean }>;
  [key: string]: unknown;
}

export interface BackendsProbeResponse {
  nlp?: BackendInfo[];
  text?: BackendInfo[];
  vision?: { device?: string; backends?: BackendInfo[]; [key: string]: unknown };
}

export interface VisionResponse extends StateEnvelope {
  detections?: { n_detections?: number; detections?: JsonRow[]; error?: string; [key: string]: unknown } | null;
  segmentation?: { n_segments?: number; regions?: JsonRow[]; error?: string; [key: string]: unknown } | null;
  zero_shot?: {
    backend?: string;
    error?: string;
    score_kind?: string;
    top_label?: string | null;
    note?: string;
    predictions?: { label: string; score?: number; probability?: number }[];
  } | null;
  embedding?: { dim?: number; image_shape?: unknown; error?: string; [key: string]: unknown } | null;
  [key: string]: unknown;
}

export interface GraphStructure {
  n_nodes?: number;
  n_edges?: number;
  n_bridges?: number;
  max_k_core?: number;
  [key: string]: unknown;
}

export interface LinkPredictionPayload {
  reason?: string;
  evaluation_scope?: { split: string; positive_holdout: number; negative_holdout: number; holdout_start?: string };
  candidate_scope?: { candidates_scored: number; total_non_edges: number };
  metrics?: { roc_auc?: number; [key: string]: unknown };
  top_predictions?: JsonRow[];
  [key: string]: unknown;
}

export interface GraphVisualization {
  nodes?: { id: string; x: number; y: number; degree: number; community: number; [key: string]: unknown }[];
  edges?: { source: string; target: string; [key: string]: unknown }[];
  [key: string]: unknown;
}

export interface GraphResponse extends StateEnvelope {
  topological_candidate_scope?: { candidates_scored: number; total_non_edges: number };
  structure?: GraphStructure | null;
  visualization?: GraphVisualization | null;
  topological_links?: JsonRow[];
  supervised_link_prediction?: LinkPredictionPayload | null;
  neural_gae_link_prediction?: LinkPredictionPayload | null;
  centrality?: JsonRow | null;
  community?: JsonRow | null;
  [key: string]: unknown;
}

export interface RecommendResponse extends StateEnvelope {
  evidence?: { source: string; status: string; reason: string | null };
  recommendations?: JsonRow[];
  [key: string]: unknown;
}

export interface SurvivalResponse extends StateEnvelope {
  n_input_rows?: number;
  n_events?: number;
  n_censored?: number;
  n_samples?: number;
  note?: string | null;
  cox?: JsonRow | null;
  km_curve?: JsonRow[];
  median_survival?: number | null;
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// Studio 10 — DAG pipeline builder
// ---------------------------------------------------------------------------

export interface DAGResponse extends StateEnvelope {
  execution?: (JsonRow & { step_outputs?: Record<string, JsonRow> }) | null;
  run_input?: { target?: string | null; split_source: string; training_rows: number; reserved_rows: number };
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// Studio 11 — MLOps registry & model monitoring
// ---------------------------------------------------------------------------

export interface RegisteredModel extends JsonRow {
  name?: string;
  stage?: string;
}

export interface DriftReport {
  cohorts?: { method: string; input_rows: number; excluded_nonfinite_rows: number;
    reference_rows: number; current_rows: number; predictors: string[]; outcomes: string[] };
  [key: string]: unknown;
}

export interface MLOpsOverviewResponse {
  registered_models?: RegisteredModel[];
  experiment_runs?: JsonRow[];
}

export interface RegisterResponse extends StateEnvelope, MLOpsOverviewResponse {}

export interface DriftResponse extends StateEnvelope {
  drift_report?: DriftReport;
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// Studio 12 — Executive reporting center
// ---------------------------------------------------------------------------

export interface ReportSection {
  key?: string;
  section_id?: string;
  title?: string;
  category?: string;
  description?: string;
  default_on?: boolean;
  has_data?: boolean;
  [key: string]: unknown;
}

export interface ReportCatalogResponse {
  sections?: ReportSection[];
  presets?: Record<string, string[]>;
}

export interface ReportSectionOut {
  id?: string;
  key?: string;
  title?: string;
  narrative?: string;
  highlights?: string[];
  category?: string;
  default_on?: boolean;
  [key: string]: unknown;
}

export interface ReportChartPreview {
  title?: string;
  caption?: string;
  section?: string;
  image_data_url?: string;
  [key: string]: unknown;
}

export interface CompiledReportResponse extends StateEnvelope {
  title?: string;
  executive_summary?: string;
  n_charts?: number;
  sections?: ReportSectionOut[];
  table_names?: string[];
  table_previews?: Record<string, { rows?: number; columns?: string[]; preview?: JsonRow[] }>;
  chart_previews?: ReportChartPreview[];
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// Studio 13 — AI analytics copilot
// ---------------------------------------------------------------------------

export interface ChatTurn {
  role: 'user' | 'assistant';
  text: string;
}

export interface ChatResponse {
  history?: ChatTurn[];
  reply?: string;
  answer?: string;
  provider_used?: string;
  suggested_actions?: string[];
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// Studio 14 — Supervisory monitor
// ---------------------------------------------------------------------------

export interface SupervisoryModelInfo extends JsonRow {
  task_type?: string | null;
  input_columns?: string[];
  input_types?: Record<string, string>;
  model_id: string;
  label: string;
  family?: string;
  target?: string;
  n_features?: number;
  feature_cols?: string[];
  metrics?: Record<string, number>;
}

export interface SupervisoryKPIs extends JsonRow {
  mae?: number;
  rmse?: number;
  baseline_mae?: number;
  mape_pct?: number | null;
  mape_eligible_rows?: number;
  mape_omitted_rows?: number;
  breach_count?: number;
  warning_count?: number;
  unavailable_count?: number;
  compliance_rate_pct?: number | null;
  model_vs_baseline_lift_pct?: number;
  mae_improvement_vs_baseline_pct?: number;
}

export interface TrendPoint {
  label?: string;
  threshold?: number;
  actual?: number | null;
  predicted?: number | null;
  baseline?: number | null;
  [key: string]: unknown;
}

export interface SPCPoint {
  label?: string;
  residual?: number | null;
  ucl?: number | null;
  lcl?: number | null;
  status?: string;
  [key: string]: unknown;
}

export interface SPCXYPoint {
  index: number;
  record_id?: string;
  actual?: number | null;
  model_pred: number;
  baseline_pred?: number | null;
  tol_upper?: number | null;
  tol_lower?: number | null;
  severity?: string;
  [key: string]: unknown;
}

export interface SPCPointXY {
  index: number;
  record_id?: string;
  residual: number;
  z_score?: number;
  severity?: string;
  [key: string]: unknown;
}

export interface SPCLimits {
  center?: number;
  warn_upper?: number;
  warn_lower?: number;
  // Aliases accepted for older persisted projects.
  center_line?: number;
  ucl?: number;
  lcl?: number;
  uwl?: number;
  lwl?: number;
  [key: string]: unknown;
}

export interface ErrorHistogramBin {
  bin?: string | number;
  label?: string;
  count?: number;
  breach?: boolean;
  [key: string]: unknown;
}

export interface FactorBreakdownItem {
  feature: string;
  signed_impact: number;
  z_shift?: number;
  live_value?: number;
  normal_ref?: number;
  [key: string]: unknown;
}

export interface SupervisoryAlarm {
  row_id: number;
  severity?: string;
  actual?: number;
  predicted?: number;
  baseline_predicted?: number;
  delta_vs_baseline?: number;
  deviation_direction?: string;
  pct_error?: number;
  top_increase_drivers?: string[];
  top_decrease_drivers?: string[];
  reason?: string;
  factor_breakdown?: FactorBreakdownItem[];
  recommended_fix?: string;
  [key: string]: unknown;
}

export interface SupervisoryEvaluation {
  evaluation_id?: string;
  input_scope?: {
    required_columns: string[];
    rows_without_observed_inputs: number;
    observed_outcome_column?: string | null;
    outcome_rows: number;
  };
  row_counts?: {
    input_rows: number;
    scored_rows: number;
    metric_evaluable_rows: number;
    compliance_evaluable_rows: number;
    telemetry_preview_rows: number;
    export_rows: number;
  };
  timestamp_utc?: string;
  champion_equation?: EquationPayload | null;
  baseline_equation?: EquationPayload | null;
  root_cause_analysis?: RootCauseReport | null;
  tolerances?: JsonRow;
  system_status?: string;
  source?: string;
  kpis?: SupervisoryKPIs;
  system_alerts?: string[];
  alarms?: SupervisoryAlarm[];
  error_histogram?: ErrorHistogramBin[];
  trend_series?: TrendPoint[];
  spc_points?: SPCPoint[];
  spc_limits?: SPCLimits | null;
  spc_unavailable_reason?: string | null;
  ratio_points?: JsonRow[];
  telemetry_rows?: JsonRow[];
  history?: JsonRow[];
}

export interface SupervisoryModelsResponse {
  models?: SupervisoryModelInfo[];
}

export interface SupervisoryTrainResponse extends SupervisoryModelsResponse, StateEnvelope {
  trained_model?: string;
  metric?: string;
  score?: number;
}

export interface SupervisoryStatusResponse {
  models?: SupervisoryModelInfo[];
  last_evaluation?: SupervisoryEvaluation | null;
  history?: JsonRow[];
  champion_equation?: EquationPayload | null;
  baseline_equation?: EquationPayload | null;
}

export interface SupervisoryEvaluateResponse extends SupervisoryEvaluation, StateEnvelope {
  history?: JsonRow[];
}

export interface RootCauseDriver extends JsonRow {
  feature: string;
  signed_impact: number;
  direction?: string;
  z_shift?: number;
  live_mean?: number;
  normal_reference?: number;
  out_of_band?: boolean;
}

export interface RemediationPlaybookItem extends JsonRow {
  priority: string;
  variable?: string;
  impact_on_target?: string;
  live_vs_normal?: string;
}

export interface RootCauseReport {
  overall_direction?: string;
  attribution_method?: string;
  attribution_scope?: string;
  summary_narrative?: string;
  mean_actual_vs_baseline_delta?: number | null;
  mean_actual_vs_baseline_pct?: number | null;
  mean_champion_vs_baseline_delta?: number;
  mean_unexplained_residual?: number | null;
  attribution_bridge?: {
    cohort_rows?: number;
    features_available?: number;
    features_attempted?: number;
    unavailable_features?: string[];
    operational_reference_columns?: string[];
    unattributed_change?: number;
    response_class?: string | number | boolean | null;
  } | null;
  increase_drivers?: RootCauseDriver[];
  decrease_drivers?: RootCauseDriver[];
  all_factor_attributions?: RootCauseDriver[];
  remediation_playbook?: RemediationPlaybookItem[];
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// Aggregated studio cache (App.tsx keeps one payload per studio result key)
// ---------------------------------------------------------------------------

export interface StudioCache {
  s01_quality?: QualityResponse | null;
  s01_clean?: CleanResponse | null;
  s02_clustering?: ClusteringResponse | null;
  s02_anomaly?: AnomalyResponse | null;
  s02_mining?: MiningResponse | null;
  s02_advanced_mining?: AdvancedMiningResult | null;
  s03_diagnostics?: DiagnosticsResponse | null;
  s04_eda?: EDAResponse | null;
  s04_hypothesis?: HypothesisResponse | null;
  s05_engineer?: EngineerResponse | null;
  s05_select?: SelectionResponse | null;
  s06_automl?: AutoMLResponse | null;
  s06_nonparametric?: NonParametricResponse | null;
  s06_dl?: DeepLearningResponse | null;
  s06_predict_single?: SinglePredictionResponse | null;
  s06_predict_batch?: BatchPredictionResponse | null;
  s07_explain?: ExplainResponse | null;
  s07_fairness?: FairnessResponse | null;
  s08_forecast?: ForecastResponse | null;
  s08_causal?: CausalResponse | null;
  s08_optimize?: OptimizeResponse | null;
  s08_simulate?: SimulateResponse | null;
  s09_nlp?: NLPResponse | null;
  s09_vision?: VisionResponse | null;
  s09_graph?: GraphResponse | null;
  s09_recommend?: RecommendResponse | null;
  s09_survival?: SurvivalResponse | null;
  s10_dag?: DAGResponse | null;
  s11_drift?: DriftResponse | null;
  s11_registered?: RegisterResponse | null;
  s12_report?: CompiledReportResponse | null;
  s13_chat?: ChatResponse | null;
  s14_supervisory?: SupervisoryEvaluation | null;
}

/** Union of every studio result key the app caches. */
export type StudioResultKey = keyof StudioCache;

/** Union of every cached studio payload. */
export type StudioPayload = StudioCache[StudioResultKey];

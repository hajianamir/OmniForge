import React, { useEffect, useState } from 'react';
import { apiGet, apiPost, apiUpload, toErrorMessage } from '../api';
import { AutoMLExecutionEvidence } from '../components/AutoMLExecutionEvidence';
import { BarChartSVG, DivergingDriverBarSVG, ForecastFanSVG, LineSeriesSVG } from '../components/Charts';
import { SimpleTable } from '../components/DataGrid';
import { StudioHelpButton } from '../components/HelpGuideModal';
import { LiveChartGenerator } from '../components/LiveChartGenerator';
import { MathEquationCard } from '../components/MathEquation';
import { ModeBar, type ExecutionMode } from '../components/ModeBar';
import type {
  AutoMLResponse,
  BackendInfo,
  BackendsResponse,
  BatchPredictionResponse,
  CausalResponse,
  DeepLearningResponse,
  ExplainResponse,
  FairnessResponse,
  ForecastResponse,
  NonParametricResponse,
  OptimizeResponse,
  SimulateResponse,
  SinglePredictionResponse,
} from '../studioTypes';
import { ProvenancePill, type StudioProps } from './StudiosPart1';

// ============================================================================
// Studio 06 — Multi-Backend AutoML, Non-Parametric Analytical Models, Deep Learning & Predictions
// ============================================================================
export const Studio06Modeling: React.FC<StudioProps> = ({ ws, onSync, studioCache, setStudioResult, openHelp }) => {
  const [tab, setTab] = useState<'automl' | 'nonparametric' | 'deep' | 'predict'>('automl');
  const [backends, setBackends] = useState<BackendInfo[]>([]);
  const [selectedBackend, setSelectedBackend] = useState('omniforge_native');
  const [carbonLimit, setCarbonLimit] = useState('');
  const [latencyLimit, setLatencyLimit] = useState('');
  const [budget, setBudget] = useState(25);
  const [cvFolds, setCvFolds] = useState(3);
  const [selectedTarget, setSelectedTarget] = useState('');
  const modelingTarget = ws.targets.length === 1 ? ws.targets[0] : ws.targets.includes(selectedTarget) ? selectedTarget : '';
  const [selectedRunRecipe, setSelectedRunRecipe] = useState<string>();
  const selection = studioCache.s05_select;
  const runScope = ws.split_lock?.active && selection?.run_scope_target === modelingTarget ? selection?.run_scope : null;
  const runScopeId = runScope ? selection?.run_scope_id ?? undefined : undefined;
  const preparedSelectionId = selectedRunRecipe === runScopeId && selectedBackend === 'multi_layer_stacker' ? selectedRunRecipe : undefined;
  const automlRes = studioCache.s06_automl ?? null;

  // Non-Parametric Analytical Suite state
  const [npMode, setNpMode] = useState<ExecutionMode>('complete');
  const [npModels, setNpModels] = useState<string[]>(['gam_spline', 'nadaraya_watson', 'kernel_ridge_rbf', 'weighted_knn', 'isotonic']);
  const [npKnots, setNpKnots] = useState(5);
  const [npDegree, setNpDegree] = useState(3);
  const [npBandwidth, setNpBandwidth] = useState<string>('');
  const [npKNeighbors, setNpKNeighbors] = useState(11);
  const [npGamma, setNpGamma] = useState<string>('');
  const npRes = studioCache.s06_nonparametric ?? null;
  const npComparisonAvailable = npRes?.comparison_status === 'available';

  const [dlArchs, setDlArchs] = useState<string[]>(['ft_transformer', 'tabnet', 'resnet_tabular', 'mlp', 'gnn_gcn']);
  const [dlEpochs, setDlEpochs] = useState(20);
  const dlRes = studioCache.s06_dl ?? null;

  const [singleRec, setSingleRec] = useState<Record<string, string>>({});
  const inputCols = ws.active_input_feature_cols?.length ? ws.active_input_feature_cols : ws.active_feature_cols;
  const singlePred = studioCache.s06_predict_single ?? null;
  const singleProbabilities = singlePred?.probabilities;
  const batchRes = studioCache.s06_predict_batch ?? null;
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    apiGet<BackendsResponse>('/api/workbench/s06/backends')
      .then((res) => setBackends(res.automl_backends || []))
      .catch(() => {});
  }, []);

  const runAutoML = async () => {
    setBusy(true); setErr(null);
    try {
      const res = await apiPost<AutoMLResponse>('/api/workbench/s06/automl', {
        target: modelingTarget,
        prepared_selection_id: preparedSelectionId,
        backend: selectedBackend,
        time_budget_seconds: budget,
        cv_folds: cvFolds,
        ...(selectedBackend === 'omniforge_native' && carbonLimit && {max_carbon_grams_co2e: Number(carbonLimit)}),
        ...(selectedBackend === 'omniforge_native' && latencyLimit && {max_inference_latency_ms: Number(latencyLimit)}),
      }, { timeoutMs: Math.max(300_000, (budget + 120) * 1000) });
      onSync(res.state);
      setStudioResult('s06_automl', res);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const toggleNpModel = (m: string) => {
    setNpModels((prev) => (prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m]));
  };

  const runNonParametric = async () => {
    setBusy(true); setErr(null);
    try {
      const allModels = ['gam_spline', 'nadaraya_watson', 'kernel_ridge_rbf', 'weighted_knn', 'isotonic'];
      const chosen = npMode === 'custom' ? npModels : npMode === 'auto' ? ['gam_spline', 'nadaraya_watson', 'kernel_ridge_rbf', 'weighted_knn'] : allModels;
      const res = await apiPost<NonParametricResponse>('/api/workbench/s06/nonparametric', {
        target: modelingTarget,
        models: chosen.length ? chosen : allModels,
        n_knots: npKnots,
        spline_degree: npDegree,
        bandwidth: npBandwidth.trim() ? Number(npBandwidth) : null,
        n_neighbors: npKNeighbors,
        rbf_gamma: npGamma.trim() ? Number(npGamma) : null,
        include_parametric_ref: true,
      });
      onSync(res.state);
      setStudioResult('s06_nonparametric', res);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const toggleArch = (a: string) => {
    setDlArchs((prev) => (prev.includes(a) ? prev.filter((x) => x !== a) : [...prev, a]));
  };

  const runDeep = async () => {
    setBusy(true); setErr(null);
    try {
      const res = await apiPost<DeepLearningResponse>('/api/workbench/s06/deep-learning', { target: modelingTarget, architectures: dlArchs, epochs: dlEpochs });
      onSync(res.state);
      setStudioResult('s06_dl', res);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const runSinglePred = async () => {
    setBusy(true); setErr(null);
    try {
      const missing = inputCols.filter(c => !singleRec[c]?.trim());
      if (missing.length) throw new Error('Enter all required inputs: ' + missing.join(', '));
      const record = Object.fromEntries(inputCols.map(c => [c, singleRec[c]]));
      const res = await apiPost<SinglePredictionResponse>('/api/workbench/s06/predict-single', { record });
      setStudioResult('s06_predict_single', res);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const runBatchPred = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true); setErr(null);
    try {
      const fd = new FormData();
      fd.append('file', file);
      const res = await apiUpload<BatchPredictionResponse>('/api/workbench/s06/predict-batch', fd);
      setStudioResult('s06_predict_batch', res);
    } catch (er: unknown) { setErr(toErrorMessage(er)); } finally { setBusy(false); e.target.value = ''; }
  };

  return (
    <div>
      <div className="studio-hero">
        <div>
          <div className="row" style={{ gap: 8, alignItems: 'center' }}>
            <h1>06 · Multi-Backend AutoML, Non-Parametric Analytical &amp; Deep Learning</h1>
            <StudioHelpButton section="studio-06" onOpenHelp={openHelp} title="Open Chapter 06: B-Spline GAM, Nadaraya-Watson, RBF Kernel Ridge, AutoML & Deep Learning Formulas" />
          </div>
          <p>4 Native SOTA AutoML Engines + 5 External Adapters, 5 True Non-Parametric Analytical Models (B-Spline GAM, Nadaraya-Watson, RBF Kernel Ridge, Weighted k-NN, Isotonic) with Closed-Form Equations, Deep Learning &amp; Predictions.</p>
        </div>
        <ProvenancePill ws={ws} />
      </div>
      {err && <div className="alert alert-error">{err}</div>}
      {tab === 'automl' && runScope && !runScopeId && <p>Prepare the Studio 05 scope again to enable fold-local selection.</p>}
      {tab === 'automl' && runScopeId && (selectedBackend === 'multi_layer_stacker'
        ? <label className="row"><input type="checkbox" checked={preparedSelectionId === runScopeId} onChange={(e) => setSelectedRunRecipe(e.target.checked ? runScopeId : undefined)} /> Refit the Studio 05 selection recipe inside each training fold</label>
        : <p>Use Multi-Layer Stacker to refit the prepared Studio 05 selection recipe inside each training fold.</p>)}
      {tab !== 'predict' && ws.targets.length > 1 && (
        <label className="field">
          Target for this run
          <select value={modelingTarget} onChange={(e) => setSelectedTarget(e.target.value)} disabled={busy}>
            <option value="">Choose one target</option>
            {ws.targets.map((target) => <option key={target} value={target}>{target}</option>)}
          </select>
        </label>
      )}
      <LiveChartGenerator studioId="06" ws={ws} studioCache={studioCache} />
      <div className="tabs">
        <button className={`tab-btn ${tab === 'automl' ? 'active' : ''}`} onClick={() => setTab('automl')}>Multi-Backend AutoML Hub</button>
        <button className={`tab-btn ${tab === 'nonparametric' ? 'active' : ''}`} onClick={() => setTab('nonparametric')}>Non-Parametric Analytical Models</button>
        <button className={`tab-btn ${tab === 'deep' ? 'active' : ''}`} onClick={() => setTab('deep')}>Paper-Grade Deep Learning Arena</button>
        <button className={`tab-btn ${tab === 'predict' ? 'active' : ''}`} onClick={() => setTab('predict')}>Future Target Predictions</button>
      </div>

      {tab === 'automl' && (
        <>
          <div className="card">
            <div className="card-title">
              <span className="row" style={{ gap: 6, alignItems: 'center' }}>
                Select AutoML Engine (Native &amp; Plug-and-Play External Backends)
                <StudioHelpButton section="model-atlas" onOpenHelp={openHelp} label="Model Selection Atlas" title="Open Master Model & Algorithm Selection Atlas" />
              </span>
            </div>
            <div className="grid-3" style={{ marginBottom: 14 }}>
              {backends.map((b) => (
                <div
                  key={b.id}
                  onClick={() => setSelectedBackend(b.id)}
                  style={{
                    padding: '10px 12px',
                    borderRadius: 10,
                    border: `1px solid ${selectedBackend === b.id ? 'var(--accent)' : 'var(--border)'}`,
                    background: selectedBackend === b.id ? 'var(--accent-bg)' : 'var(--bg)',
                    cursor: 'pointer',
                  }}
                >
                  <div className="row" style={{ justifyContent: 'space-between', marginBottom: 4 }}>
                    <strong style={{ fontSize: 12.5 }}>{b.name}</strong>
                    <span className={`badge ${b.available ? 'badge-green' : 'badge-amber'}`}>
                      {b.available ? (b.category === 'native' ? 'NATIVE' : `v${b.version || 'OK'}`) : 'FALLBACK'}
                    </span>
                  </div>
                  <div style={{ fontSize: 11.5, color: 'var(--text-dim)' }}>{b.description}</div>
                </div>
              ))}
            </div>
            <div className="row">
              <label className="field">Time Budget (sec)
                <input type="number" min={5} max={180} value={budget} onChange={(e) => setBudget(Number(e.target.value))} style={{ width: 100 }} />
              </label>
              <label className="field">CV Folds
                <input type="number" min={2} max={10} value={cvFolds} onChange={(e) => setCvFolds(Number(e.target.value))} style={{ width: 80 }} />
              </label>
              {selectedBackend === 'omniforge_native' && <>
                <label className="field">Carbon limit (g CO₂e)
                  <input type="number" min={0} step="any" placeholder="Optional" value={carbonLimit} onChange={e => setCarbonLimit(e.target.value)} />
                </label>
                <label className="field">Latency limit (ms)
                  <input type="number" min={0} step="any" placeholder="Optional" value={latencyLimit} onChange={e => setLatencyLimit(e.target.value)} />
                </label>
              </>}
              <button className="btn btn-primary" disabled={busy || !ws.has_dataset || !modelingTarget} onClick={runAutoML}>
                {busy ? <span className="spinner" /> : null} Launch AutoML Tournament
              </button>
            </div>
            {selectedBackend === 'omniforge_native' && <p>The native time budget controls search scheduling. Running fits, final refitting and evaluation can extend runtime.</p>}
          </div>

          {automlRes && (
            <div className="card">
              <div className="card-title">
                <span>Selected Candidate Leaderboard{automlRes.target ? ` · ${automlRes.target}` : ''} ({automlRes.backend_used ?? 'native'})</span>
                <span className="badge">Point Lift vs Strong Reference: {automlRes.lift_over_baseline?.toFixed(4) ?? 'Unavailable'}</span>
              </div>
              {automlRes.lift_comparison?.status === 'available' ? (
                <p>Paired interval: [{automlRes.lift_comparison.ci_lower?.toFixed(4)}, {automlRes.lift_comparison.ci_upper?.toFixed(4)}]. The point lift alone does not establish improvement.</p>
              ) : (
                <p>Paired comparison unavailable{automlRes.lift_comparison?.reason ? `: ${automlRes.lift_comparison.reason}` : '.'}</p>
              )}
              {automlRes.fallback_reason && <div className="alert alert-warn">{automlRes.fallback_reason}</div>}
              <div className="kpi-grid">
                <div className="kpi-card"><div className="kpi-label">Selected Model</div><div className="kpi-value" style={{ fontSize: 16 }}>{automlRes.best_model_name}</div></div>
                <div className="kpi-card"><div className="kpi-label">{automlRes.metadata?.evaluation?.best_score_partition === 'test' ? 'Test ' : ''}{automlRes.primary_metric}</div><div className="kpi-value">{Number(automlRes.best_score).toFixed(4)}</div></div>
                <div className="kpi-card"><div className="kpi-label">Strong Baseline</div><div className="kpi-value">{automlRes.baseline_score?.toFixed(4) ?? 'Unavailable'}</div></div>
                <div className="kpi-card"><div className="kpi-label">Runtime</div><div className="kpi-value">{automlRes.elapsed_seconds}s</div></div>
              </div>
              {automlRes.metadata?.evaluation?.best_score_partition === 'test' && (
                <p>The selected model and reference scores use {automlRes.metadata.evaluation.n_test} held-out rows. The leaderboard describes backend selection, not performance on that holdout.</p>
              )}
              <AutoMLExecutionEvidence result={automlRes} />
              {automlRes.metadata?.evaluation?.candidate_scores_backend_specific && (
                <p>Backend-specific leaderboard scores are not directly comparable. Compare only the selected-model metric on the same held-out rows and feature scope. “—” means a count is unavailable.</p>
              )}
              {!automlRes.metadata?.evaluation?.candidate_scores_backend_specific && (automlRes.leaderboard?.length ?? 0) > 0 && (
                <div style={{ marginBottom: 14 }}>
                  <BarChartSVG
                    title={`AutoML Candidate Leaderboard (${automlRes.primary_metric || 'Score'})`}
                    horizontal
                    items={(automlRes.leaderboard || []).slice(0, 14).flatMap((row, idx) => {
                      const metricKey = automlRes.primary_metric || '';
                      const rawVal = Number(row[metricKey] ?? row.score ?? row.cv_score ?? row.primary_score ?? NaN);
                      const label = String(row.model ?? row.model_name ?? `Model ${idx + 1}`);
                      return Number.isFinite(rawVal)
                        ? [{ label, value: rawVal, color: label === automlRes.best_model_name ? '#34d399' : String(row.family || '').toLowerCase().includes('baseline') ? '#a78bfa' : '#38bdf8' }]
                        : [];
                    })}
                  />
                </div>
              )}
              {automlRes.metadata?.evaluation?.leaderboard_partition === 'validation' && (
                <p>Validation rank includes reference baselines. A baseline can rank first without being the selected candidate.</p>
              )}
              <SimpleTable title="Ranked Candidates & Comparison Evidence" rows={(automlRes.leaderboard || []).map(row => ({
                Role: (row.model ?? row.model_name) === automlRes.best_model_name ? 'Selected model'
                  : row.family === 'baseline' ? 'Reference baseline' : 'Candidate',
                ...row,
              }))} />
              {automlRes.equation && (automlRes.equation.formula_plain || automlRes.equation.equation_text) && (
                <div style={{ marginTop: 14 }}>
                  <MathEquationCard
                    defaultOpenCode
                    eq={{
                      ...automlRes.equation,
                      model_name: automlRes.equation.model_name || automlRes.best_model_name || '',
                      formula_plain: automlRes.equation.formula_plain || automlRes.equation.equation_text,
                      primary_metric: automlRes.primary_metric,
                      primary_score: automlRes.best_score,
                      comparison_reference_label: automlRes.baseline_name ?? 'Strong Reference',
                      naive_floor_score: automlRes.baseline_score ?? undefined,
                      lift_over_naive: automlRes.lift_over_baseline ?? undefined,
                      lift_comparison: automlRes.lift_comparison,
                      selection_criterion: automlRes.metadata?.evaluation?.leaderboard_partition === 'validation'
                        ? `Selected by validation ${automlRes.primary_metric ?? 'score'}`
                        : 'Selected by the active AutoML backend',
                      acceptance_status: automlRes.leaderboard?.find(row => row.model === automlRes.best_model_name)?.acceptance_status as string | undefined,
                      acceptance_reasons: [
                        `Selected by ${automlRes.backend_used} in ${automlRes.elapsed_seconds}s.`,
                        `Achieved ${automlRes.primary_metric ?? ''}=${Number(automlRes.best_score).toFixed(4)} vs strong baseline ${automlRes.baseline_score?.toFixed(4) ?? 'Unavailable'} (lift ${automlRes.lift_over_baseline?.toFixed(4) ?? 'unavailable'}).`,
                      ],
                    }}
                  />
                </div>
              )}
            </div>
          )}
        </>
      )}

      {tab === 'nonparametric' && (
        <>
          <div className="card">
            <div className="card-title">
              <span>Non-Parametric Analytical Suite (Distribution-Free Smooth &amp; Local Estimators)</span>
              <ModeBar mode={npMode} onChange={setNpMode} />
            </div>
            <p style={{ margin: '0 0 12px', fontSize: 12.5, color: 'var(--text-muted)' }}>
              Benchmarks <strong>5 distribution-free analytical models</strong> — Penalized B-Spline GAM, Nadaraya-Watson Gaussian Kernel Estimator, RBF Kernel Ridge (RKHS Dual), Distance-Weighted k-NN, and Isotonic Monotonic Regression — head-to-head against a Parametric Linear/Logistic reference to compare cross-validated predictive performance, not to test for nonlinearity.
            </p>
            {npMode === 'custom' && (
              <div className="chip-grid" style={{ marginBottom: 12 }}>
                {[
                  ['gam_spline', 'Penalized B-Spline GAM'],
                  ['nadaraya_watson', 'Nadaraya-Watson Gaussian Kernel'],
                  ['kernel_ridge_rbf', 'RBF Kernel Ridge (RKHS)'],
                  ['weighted_knn', 'Distance-Weighted k-NN'],
                  ['isotonic', 'Isotonic Monotonic (PAVA)'],
                ].map(([id, label]) => (
                  <button key={id} type="button" className={`chip ${npModels.includes(id) ? 'selected' : ''}`} onClick={() => toggleNpModel(id)}>
                    {label}
                  </button>
                ))}
              </div>
            )}
            <div className="grid-4" style={{ marginBottom: 12 }}>
              <label className="field">B-Spline Knots
                <input type="number" min={3} max={12} value={npKnots} onChange={(e) => setNpKnots(Number(e.target.value))} />
              </label>
              <label className="field">Spline Degree
                <input type="number" min={1} max={3} value={npDegree} onChange={(e) => setNpDegree(Number(e.target.value))} />
              </label>
              <label className="field">Kernel Bandwidth h (blank=Scott)
                <input type="number" step={0.1} min={0.05} placeholder="Auto Scott's Rule" value={npBandwidth} onChange={(e) => setNpBandwidth(e.target.value)} />
              </label>
              <label className="field">k-NN Neighbors / RBF γ
                <div className="row" style={{ gap: 6 }}>
                  <input type="number" min={3} max={51} value={npKNeighbors} onChange={(e) => setNpKNeighbors(Number(e.target.value))} style={{ width: '50%' }} title="k-NN neighbors" />
                  <input type="number" step={0.05} min={0.001} placeholder="Auto γ" value={npGamma} onChange={(e) => setNpGamma(e.target.value)} style={{ width: '50%' }} title="RBF gamma (blank=median heuristic)" />
                </div>
              </label>
            </div>
            <button className="btn btn-primary" disabled={busy || !ws.has_dataset || !modelingTarget} onClick={runNonParametric}>
              {busy ? <span className="spinner" /> : null} Run Non-Parametric Analytical Benchmark ({npMode.toUpperCase()})
            </button>
          </div>

          {npRes && (
            <>
              <div className="alert alert-info">
                <strong>Descriptive CV Comparison ({npRes.target} · {npRes.task_type}):</strong>{' '}
                {npRes.cv_lift_heuristic_threshold != null || npRes.comparison_status === 'unavailable'
                  ? npRes.verdict
                  : 'This benchmark compares observed CV scores; it is not a statistical test of nonlinearity.'}
              </div>
              <div className="kpi-grid">
                <div className="kpi-card">
                  <div className="kpi-label">Top Scoring Non-Parametric Candidate</div>
                  <div className="kpi-value" style={{ fontSize: 15 }}>{npRes.best_model_name || 'Unavailable'}</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Best Non-Parametric ({String(npRes.primary_metric || '').toUpperCase()})</div>
                  <div className="kpi-value">{npRes.best_nonparametric_score?.toFixed(4) ?? 'Unavailable'}</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Parametric Reference</div>
                  <div className="kpi-value">{npRes.parametric_reference_score?.toFixed(4) ?? 'Unavailable'}</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Lift vs Parametric</div>
                  <div className="kpi-value" style={{ color: npRes.nonparametric_outperforms_parametric === true ? 'var(--green)' : 'var(--text)' }}>
                    {npRes.lift_vs_parametric !== null && npRes.lift_vs_parametric !== undefined ? `${Number(npRes.lift_vs_parametric) >= 0 ? '+' : ''}${Number(npRes.lift_vs_parametric).toFixed(4)}` : 'Unavailable'}
                  </div>
                </div>
              </div>

              <div className="card">
                <div className="card-title">
                  <span>{npComparisonAvailable ? 'Non-Parametric vs. Parametric Analytical Leaderboard' : 'Non-Parametric Candidate Leaderboard'}</span>
                  <span className="badge badge-accent">Runtime: {npRes.elapsed_seconds}s{npRes.comparison_status === 'unavailable' ? ' · Comparison unavailable' : ''}</span>
                </div>
                {(npRes.leaderboard?.length ?? 0) > 0 && (
                  <div style={{ marginBottom: 14 }}>
                    <BarChartSVG
                      title={`${npComparisonAvailable ? 'Non-Parametric vs. Parametric Benchmark' : 'Non-Parametric Candidate Scores'} (${npRes.primary_metric || 'Score'})`}
                      horizontal
                      items={(npRes.leaderboard || []).slice(0, 12).flatMap((row, idx) => {
                        const sc = Number(row.primary_score ?? row.score ?? NaN);
                        const lbl = String(row.model_name ?? row.model ?? `Estimator ${idx + 1}`);
                        return Number.isFinite(sc)
                          ? [{ label: lbl, value: sc, color: row.is_nonparametric === false ? '#a78bfa' : idx === 0 && npComparisonAvailable ? '#34d399' : '#38bdf8' }]
                          : [];
                      })}
                    />
                  </div>
                )}
                <SimpleTable title="Non-Parametric Analytical Leaderboard" rows={npRes.leaderboard || []} />
              </div>

              {(npRes.spline_components?.length ?? 0) > 0 && (
                <div className="card">
                  <div className="card-title">
                    <span>Additive Penalized B-Spline GAM Component Decomposition</span>
                    <span className="badge badge-green">Per-Feature Smooth fⱼ(xⱼ) Effects</span>
                  </div>
                  <div style={{ marginBottom: 14 }}>
                    <BarChartSVG
                      title="GAM Smooth Feature Variance Share (%)"
                      horizontal
                      items={(npRes.spline_components || []).slice(0, 14).flatMap((sc) => {
                        const feat = String(sc.feature ?? '');
                        const share = Number(sc.variance_share_pct ?? sc.effect_std ?? NaN);
                        return feat && Number.isFinite(share) ? [{ label: feat, value: share, color: '#34d399' }] : [];
                      })}
                    />
                  </div>
                  <SimpleTable title="GAM Smooth Component Contributions" rows={npRes.spline_components || []} />
                </div>
              )}

              {(npRes.equations?.length ?? 0) > 0 && (
                <div className="card">
                  <div className="card-title">
                    <span>Exact Non-Parametric Analytical Mathematical Equations</span>
                    <span className="badge badge-accent">{(npRes.equations ?? []).length} Models · Closed-Form + LaTeX + Python</span>
                  </div>
                  {(npRes.equations ?? []).map((eq, idx) => (
                    <MathEquationCard key={`np-eq-${eq.model_name || idx}`} eq={{ ...eq, model_name: eq.model_name || `NP Model ${idx + 1}`, target_name: eq.target_name || npRes.target || '' }} />
                  ))}
                </div>
              )}
            </>
          )}
        </>
      )}

      {tab === 'deep' && (
        <div className="card">
          <div className="card-title">Paper-Grade Deep Learning vs. Strong Baselines</div>
          <div className="chip-grid" style={{ marginBottom: 14 }}>
            {[
              ['ft_transformer', 'FT-Transformer ([CLS] GEGLU)'],
              ['tabnet', 'TabNet (Sparsemax Masks)'],
              ['resnet_tabular', 'ResNet-Tabular (Gorishniy 2021)'],
              ['mlp', 'Residual MLP'],
              ['cnn1d', '1D-CNN'],
              ['gnn_gcn', 'GNN (GCN)'],
              ['gnn_gat', 'GNN (Multi-Head GAT)'],
              ['gnn_graphsage', 'GNN (GraphSAGE)'],
            ].map(([id, label]) => (
              <button key={id} className={`chip ${dlArchs.includes(id) ? 'selected' : ''}`} onClick={() => toggleArch(id)}>{label}</button>
            ))}
          </div>
          <div className="row" style={{ marginBottom: 14 }}>
            <label className="field">Epochs
              <input type="number" min={5} max={100} value={dlEpochs} onChange={(e) => setDlEpochs(Number(e.target.value))} style={{ width: 90 }} />
            </label>
            <button className="btn btn-primary" disabled={busy || !ws.has_dataset || !modelingTarget || !dlArchs.length} onClick={runDeep}>
              {busy ? <span className="spinner" /> : null} Benchmark Deep Architectures
            </button>
          </div>
          {dlRes && (
            <>
              {dlRes.selection?.leaderboard_partition === 'development_validation' && (
                <>
                  <p>Models were fitted on {dlRes.selection.n_fit} rows and ranked on {dlRes.selection.n_validation} validation rows. The split excluded {dlRes.selection.n_gap} gap rows.</p>
                  <SimpleTable title={`Held-out ${dlRes.metric ?? 'score'} (${dlRes.evaluation?.n_test ?? 'unknown'} rows)`} rows={[
                    { role: 'Selected model', model: dlRes.selection.selected_model, score: dlRes.selection.holdout_score ?? 'Unavailable' },
                    { role: 'Baseline reference', model: dlRes.selection.reference_model, score: dlRes.selection.reference_holdout_score ?? 'Unavailable' },
                  ]} />
                </>
              )}
              {(dlRes.results?.length ?? 0) > 0 && (
                <div className="grid-2" style={{ marginBottom: 14 }}>
                  <BarChartSVG
                    title={dlRes.selection ? "Development Validation Scores" : "Deep Learning vs. Baseline Benchmark Scores"}
                    horizontal
                    items={(dlRes.results || []).slice(0, 14).flatMap((r, idx) => {
                      const sc = Number(r.score ?? NaN);
                      const lbl = String(r.model ?? `Arch ${idx + 1}`);
                      return Number.isFinite(sc)
                        ? [{ label: lbl, value: sc, color: String(r.family || '').toLowerCase() === 'baseline' ? '#a78bfa' : '#38bdf8' }]
                        : [];
                    })}
                  />
                  {(() => {
                    const curveSeries = (dlRes.results || []).flatMap((r) => {
                      const curve = Array.isArray(r.loss_curve) ? (r.loss_curve as number[]) : [];
                      const pts = curve
                        .map((val, epochIdx) => ({ x: epochIdx + 1, y: Number(val) }))
                        .filter((p) => Number.isFinite(p.y));
                      return pts.length >= 2 ? [{ name: String(r.model || 'Neural Net'), points: pts }] : [];
                    });
                    return curveSeries.length > 0 ? (
                      <LineSeriesSVG
                        title="Neural Training Loss Convergence Curves"
                        subtitle="Epoch-by-epoch training loss across deep architectures"
                        xLabel="Epoch"
                        yLabel="Loss"
                        series={curveSeries}
                      />
                    ) : null;
                  })()}
                </div>
              )}
              <SimpleTable rows={(dlRes.results || []).map(({ loss_curve: _lossCurve, ...rest }) => rest)} />
              {dlRes.feature_importances && Object.keys(dlRes.feature_importances).length > 0 && (
                <div className="grid-2" style={{ marginTop: 16 }}>
                  {Object.entries(dlRes.feature_importances).map(([mName, list]) => (
                    <div className="card" key={mName} style={{ marginBottom: 0 }}>
                      <div className="card-title">{mName} — Attention / Sparsemax Feature Masks</div>
                      <BarChartSVG horizontal items={(list || []).map((x) => ({ label: x.feature, value: x.importance }))} />
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {tab === 'predict' && (
        <div className="grid-2">
          <div className="card">
            <div className="card-title">Single-Record Interactive Scoring</div>
            {inputCols.length ? (
              <>
                <p>Enter raw values; leave a field blank to use the trained model's missing-value handling.</p>
                <div className="grid-2" style={{ marginBottom: 12 }}>
                  {inputCols.map((c) => (
                    <label className="field" key={c}>{c}
                      <input
                        type={ws.active_input_feature_types?.[c] === 'numeric' ? 'number' : 'text'}
                        step={ws.active_input_feature_types?.[c] === 'numeric' ? 'any' : undefined}
                        placeholder={ws.active_input_feature_types?.[c] === 'datetime' ? 'ISO 8601 datetime' : ''}
                        value={singleRec[c] ?? ''}
                        onChange={(e) => setSingleRec({ ...singleRec, [c]: e.target.value })}
                      />
                    </label>
                  ))}
                </div>
                <button className="btn btn-primary" disabled={busy} onClick={runSinglePred}>Predict Target</button>
                {singlePred && (
                  <div style={{ marginTop: 12 }}>
                    <div className="alert alert-success" role="status">Prediction ({singlePred.model}): <strong>{String(singlePred.prediction)}</strong></div>
                    {singlePred.probability_error && <p role="status">{singlePred.probability_error}</p>}
                    {singleProbabilities && singlePred.probability_classes &&
                      singleProbabilities.length === singlePred.probability_classes.length && (
                        <SimpleTable
                          title="Class probabilities"
                          rows={singlePred.probability_classes.map((label, index) => ({
                            Class: String(label),
                            Probability: singleProbabilities[index].toLocaleString(undefined, { style: 'percent', maximumFractionDigits: 2 }),
                          }))}
                        />
                    )}
                  </div>
                )}
              </>
            ) : <div style={{ color: 'var(--text-dim)' }}>Train a model in the AutoML tab first to activate scoring.</div>}
          </div>
          <div className="card">
            <div className="card-title">Batch Target-Free CSV Scoring</div>
            <input type="file" accept=".csv" onChange={runBatchPred} disabled={busy || !ws.active_model_name} />
            {batchRes && (
              <div style={{ marginTop: 12 }}>
                <div className="alert alert-success">Scored {batchRes.n_rows} future rows!</div>
                <SimpleTable rows={batchRes.preview || []} maxRows={20} />
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

// ============================================================================
// Studio 07 — Responsible AI (Explainability, Fairness & Governance)
// ============================================================================
export const Studio07Responsible: React.FC<StudioProps> = ({ ws, studioCache, setStudioResult, openHelp }) => {
  const expRes = studioCache.s07_explain ?? null;
  const explanationResponse = expRes?.explanation_response === 'class_probability' && expRes.explanation_class != null
    ? `Probability of ${String(expRes.explanation_class)}`
    : 'Predicted response';
  const fairRes = studioCache.s07_fairness ?? null;
  const fairness = fairRes?.fairness;
  const comparableGroups = Object.keys(fairness?.group_metrics ?? {}).length >= 2;
  const parityDifference = fairness?.demographic_parity_diff ?? fairness?.demographic_parity_difference;
  const [rowIdx, setRowIdx] = useState(0);
  const [sensCol, setSensCol] = useState(ws.categorical_columns[0] || ws.columns[0] || '');
  const [clusterCol, setClusterCol] = useState('');
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const [pdpFeature, setPdpFeature] = useState('');
  const [classLabel, setClassLabel] = useState('');
  useEffect(() => {
    setSensCol(ws.categorical_columns[0] || ws.columns[0] || '');
    setClusterCol('');
    setPdpFeature('');
    setClassLabel('');
    setRowIdx(0);
  }, [ws.session_id, ws.dataset_name, ws.active_model_name, ws.columns.join('\0')]);

  const runExplain = async () => {
    setBusy(true); setErr(null);
    try {
      let label: unknown = classLabel.trim();
      if (classLabel.trim()) {
        try { label = JSON.parse(classLabel); } catch { /* Plain text class name. */ }
      }
      const res = await apiPost<ExplainResponse>('/api/workbench/s07/explain', {
        row_index: rowIdx,
        ...(pdpFeature && {feature_for_pdp: pdpFeature}),
        ...(classLabel.trim() && {class_label: label}),
      });
      setStudioResult('s07_explain', res);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const runFair = async () => {
    setBusy(true); setErr(null);
    try {
      const res = await apiPost<FairnessResponse>('/api/workbench/s07/fairness', {
        sensitive_col: sensCol || ws.columns[0],
        cluster_col: clusterCol && clusterCol !== sensCol && ws.columns.includes(clusterCol) ? clusterCol : null,
      });
      setStudioResult('s07_fairness', res);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  return (
    <div>
      <div className="studio-hero">
        <div>
          <div className="row" style={{ gap: 8, alignItems: 'center' }}>
            <h1>07 · Responsible AI — Explainability, Fairness &amp; Governance</h1>
            <StudioHelpButton section="studio-07" onOpenHelp={openHelp} title="Open Chapter 07: SHAP, Permutation Importance, PDP & Fairness 4/5ths Rule" />
          </div>
          <p>Permutation/SHAP global &amp; local attribution, Partial Dependence curves, Demographic Parity / Disparate Impact audits &amp; Model Cards.</p>
        </div>
        <ProvenancePill ws={ws} />
      </div>
      {err && <div className="alert alert-error">{err}</div>}
      <LiveChartGenerator studioId="07" ws={ws} studioCache={studioCache} />
      <div className="grid-2">
        <div className="card">
          <div className="card-title">Global Permutation Importance &amp; Local Explanation</div>
          <div className="row" style={{ marginBottom: 12 }}>
            <label className="field">Instance Index
              <input type="number" min={0} value={rowIdx} onChange={(e) => setRowIdx(Number(e.target.value))} style={{ width: 90 }} />
            </label>
            <label className="field">Partial dependence feature
              <select value={pdpFeature} onChange={e => setPdpFeature(e.target.value)}>
                <option value="">Automatic</option>
                {ws.active_feature_cols.map(c => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
            <label className="field">Class label
              <input value={classLabel} placeholder="Optional" onChange={e => setClassLabel(e.target.value)} />
            </label>
            <button className="btn btn-primary" disabled={busy || !ws.active_model_name} onClick={runExplain}>Run Explainability</button>
          </div>
          {expRes?.heldout_rows != null && (
            <p>Importance score uses {expRes.global_importance_metric === 'accuracy' ? 'accuracy' : 'R²'} on {expRes.heldout_rows.toLocaleString()} held-out rows.</p>
          )}
          {expRes?.explanation_error && <p className="alert alert-warning" role="status">{expRes.explanation_error}</p>}
          {expRes?.global_importance_error && <p className="alert alert-warning" role="status">{expRes.global_importance_error}</p>}
          {expRes?.global_importance && (
            <BarChartSVG
              title="Global Permutation Importance"
              horizontal
              items={Object.entries(expRes.global_importance).flatMap(([label, entry]) => {
                const value = typeof entry === 'number' ? entry : entry?.importance_mean;
                return typeof value === 'number' && Number.isFinite(value) ? [{ label, value }] : [];
              })}
            />
          )}
          {expRes?.local_explanation && !Array.isArray(expRes.local_explanation) &&
            typeof expRes.local_explanation.prediction === 'number' && typeof expRes.local_explanation.expected_value === 'number' &&
            typeof expRes.local_explanation.attributions === 'object' && expRes.local_explanation.attributions !== null && (
            <div style={{ marginTop: 14 }}>
              <DivergingDriverBarSVG
                title={`Local Instance #${expRes.row_index ?? rowIdx} Attribution Waterfall`}
                subtitle={`${explanationResponse} = ${expRes.local_explanation.prediction.toFixed(4)} vs expected response ${expRes.local_explanation.expected_value.toFixed(4)}`}
                items={Object.entries(expRes.local_explanation.attributions as Record<string, unknown>).flatMap(([feature, val]) =>
                  typeof val === 'number' && Number.isFinite(val) ? [{ feature, signed_impact: val }] : [],
                )}
              />
            </div>
          )}
          {expRes?.pdp && !Array.isArray(expRes.pdp) && Array.isArray(expRes.pdp.grid) && Array.isArray(expRes.pdp.pdp_mean) && expRes.pdp.grid.length >= 2 && (
            <div style={{ marginTop: 14 }}>
              <LineSeriesSVG
                title={`Partial Dependence Curve (PDP) — ${String(expRes.pdp.feature || expRes.pdp_feature || 'Top Feature')}`}
                subtitle="Marginal model response ± 1σ ICE band"
                xLabel={String(expRes.pdp.feature || expRes.pdp_feature || 'Feature Value')}
                yLabel={explanationResponse}
                series={[
                  {
                    name: String(expRes.pdp.feature || expRes.pdp_feature || 'PDP'),
                    color: '#38bdf8',
                    points: expRes.pdp.grid.map((gx, i) => {
                      const meanVal = Number(expRes.pdp && !Array.isArray(expRes.pdp) ? expRes.pdp.pdp_mean?.[i] : NaN);
                      const stdVal = Number(expRes.pdp && !Array.isArray(expRes.pdp) ? expRes.pdp.pdp_std?.[i] : NaN);
                      return {
                        x: Number(gx),
                        y: meanVal,
                        lower: Number.isFinite(stdVal) ? meanVal - stdVal : null,
                        upper: Number.isFinite(stdVal) ? meanVal + stdVal : null,
                      };
                    }),
                  },
                ]}
              />
            </div>
          )}
        </div>
        <div className="card">
          <div className="card-title">Fairness Audit &amp; Compliance Model Card</div>
          <div className="row" style={{ marginBottom: 12 }}>
            <label className="field">Protected attribute
              <select value={sensCol} onChange={(e) => { setSensCol(e.target.value); if (e.target.value === clusterCol) setClusterCol(''); }}>
                {ws.columns.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
            <label className="field">Cluster ID
              <select value={clusterCol} onChange={(e) => setClusterCol(e.target.value)}>
                <option value="">Automatic (use Split Lock group)</option>
                {ws.columns.filter((c) => c !== sensCol).map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
            <button className="btn btn-primary" disabled={busy || !ws.active_model_name} onClick={runFair}>Run Fairness Audit</button>
          </div>
          {fairRes && (
            <>
              {fairness?.assessed_row_count != null && (
                <p>Assessed rows: {fairness.assessed_row_count}. Unsupported predictions: {fairness.invalid_prediction_count ?? 0}. Unsupported labels: {fairness.invalid_label_count ?? 0}.</p>
              )}
              {fairRes.fairness?.cluster_attribute && <p>{fairRes.fairness.n_clusters} independent clusters assumed by {fairRes.fairness.cluster_attribute}.</p>}
              {fairRes.fairness?.demographic_parity_ci_95 && (
                <p>95% interval for the parity difference {fairRes.fairness.demographic_parity_ci_95.map((v) => v.toFixed(3)).join(' to ')}.</p>
              )}
              {fairRes.fairness?.assessment_status === 'insufficient_evidence' && (
                <div className="alert alert-warning">Insufficient evidence. {fairRes.fairness.violations?.join(' ')}</div>
              )}
              <div className="kpi-grid">
                <div className="kpi-card"><div className="kpi-label">Demographic Parity Diff</div><div className="kpi-value">{(comparableGroups && parityDifference != null) ? parityDifference.toFixed(4) : 'Unavailable'}</div></div>
                <div className="kpi-card"><div className="kpi-label">Disparate Impact</div><div className="kpi-value">{(comparableGroups && fairness?.disparate_impact_ratio != null) ? fairness.disparate_impact_ratio.toFixed(3) : 'Unavailable'}</div></div>
              </div>
              {fairRes.fairness?.group_metrics && Object.keys(fairRes.fairness.group_metrics).length > 0 && (
                <div style={{ marginBottom: 12 }}>
                  <BarChartSVG
                    title="Protected Group Selection Rate"
                    horizontal
                    items={Object.entries(fairRes.fairness.group_metrics).slice(0, 12).flatMap(([grp, m]) => {
                      const rate = Number(m?.selection_rate ?? m?.positive_rate ?? NaN);
                      return Number.isFinite(rate) ? [{ label: `Group ${grp}`, value: rate, color: '#34d399' }] : [];
                    })}
                  />
                </div>
              )}
              <pre className="code-block" style={{ maxHeight: 260 }}>{fairRes.model_card_markdown}</pre>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

// ============================================================================
// Studio 08 — Forecasting (N-BEATS / PatchTST / TFT), Causal, Opt & Simulation
// ============================================================================
export const Studio08Decision: React.FC<StudioProps> = ({ ws, onSync, studioCache, setStudioResult, openHelp }) => {
  const [tab, setTab] = useState<'forecast' | 'causal' | 'opt' | 'sim'>('forecast');
  const [targetCol, setTargetCol] = useState(ws.numeric_columns[0] || '');
  const [deepArch, setDeepArch] = useState('tft');
  const [horizon, setHorizon] = useState(14);
  const [forecastOrder, setForecastOrder] = useState<'' | 'row_order' | 'time_column'>('');
  const [forecastTime, setForecastTime] = useState('');
  const [forecastConfidence, setForecastConfidence] = useState(0.95);
  const [calibrationOrigins, setCalibrationOrigins] = useState(0);
  const [evaluationOrigins, setEvaluationOrigins] = useState(3);
  const foreRes = studioCache.s08_forecast ?? null;
  const classical = foreRes?.classical_summary;
  const calibration = classical?.metadata?.champion_interval_calibration;
  const heuristicNativeBands = calibration?.status !== 'applied' && (
    classical?.metadata?.champion_native_interval?.coverage_guaranteed === false
    || classical?.champion_model === 'ML_GradientBoosting'
    || classical?.champion_model === 'ML_RandomForest'
  );
  const evaluation = calibration?.evaluation;
  const classicalTitle = classical?.champion_model
    ? calibration?.status === 'applied'
      ? `${classical.champion_model} with calibrated intervals`
      : heuristicNativeBands
        ? `${classical.champion_model} with heuristic intervals`
        : `Classical forecast · ${classical.champion_model}`
    : 'Classical forecast';
  const percent = (value: number | null | undefined) => value == null ? '—' : `${(100 * value).toFixed(1)}%`;
  const forecastColumns = ws.columns.filter((c) => !ws.excluded_columns.includes(c) && !ws.audit_only_columns?.includes(c));
  const numericForecastColumns = ws.numeric_columns.filter((c) => forecastColumns.includes(c));
  const forecastTarget = numericForecastColumns.includes(targetCol) ? targetCol : numericForecastColumns[0] ?? '';
  const selectedForecastTime = forecastColumns.includes(forecastTime) && forecastTime !== forecastTarget ? forecastTime : '';
  const deepExecution = foreRes?.deep_execution;
  const deepIntervals = foreRes?.deep_intervals;
  const forecastComparison = foreRes?.comparison;
  const intervalNames: Record<string, string> = {
    heldout_leadwise_quantile_residual: 'Held-out leadwise quantile adjustment',
    heldout_leadwise_absolute_error: 'Held-out leadwise absolute error',
    native_quantile_head: 'Native quantile head',
    recursive_native_quantile_head: 'Recursive quantile head',
    analytical_increment_scale_sqrt_lead: 'Analytical √lead band',
  };
  const numberOrDash = (value: number | null | undefined) => value == null ? '—' : value.toPrecision(4);

  const [treatCol, setTreatCol] = useState('');
  const [outCol, setOutCol] = useState('');
  const [causalMethod, setCausalMethod] = useState('aipw');
  const [postCol, setPostCol] = useState('');
  const [causalCluster, setCausalCluster] = useState('');
  const [adjustmentMode, setAdjustmentMode] = useState<'none' | 'columns' | ''>('');
  const [adjustmentColumns, setAdjustmentColumns] = useState<string[]>([]);
  const causalRes = studioCache.s08_causal?.causal ?? null;
  const causalDesign = causalRes?.study_design;
  const causalCounts = causalRes?.sample_accounting ?? causalRes?.details?.sample_accounting;
  const causalAssumptions = causalRes?.identification_assumptions ?? causalRes?.details?.identification_assumptions;
  const causalOverlap = causalRes?.details?.treatment_contract?.estimated_propensity_overlap;
  const excludedFromStudy = new Set([
    ...ws.excluded_columns, ...ws.audit_only_columns ?? [], ...ws.protected_engineered_columns ?? [],
  ]);
  const causalStudyCols = ws.columns.filter((column) => !excludedFromStudy.has(column));
  const splitControls = new Set([ws.split_lock?.row_id_col, ws.split_lock?.time_col, ws.split_lock?.group_col]);
  const causalValueCols = causalStudyCols.filter((column) => !splitControls.has(column));
  const adjustmentOptions = causalValueCols.filter(
    (column) => column !== treatCol && column !== outCol && !ws.targets.includes(column),
  );
  const isDid = causalMethod === 'clustered_did';
  const optRes = studioCache.s08_optimize?.optimization ?? null;
  const [portfolioAssets, setPortfolioAssets] = useState<string[]>([]);
  const [portfolioInput, setPortfolioInput] = useState<'' | 'prices' | 'returns'>('');
  const [portfolioOrder, setPortfolioOrder] = useState<'' | 'row_order' | 'time_column'>('');
  const [portfolioClock, setPortfolioClock] = useState('');
  const [portfolioUnit, setPortfolioUnit] = useState<'' | 'fraction' | 'percent'>('');
  const [portfolioCovariance, setPortfolioCovariance] = useState<'sample_covariance' | 'ledoit_wolf'>('sample_covariance');
  const portfolioColumns = ws.columns.filter((column) => !ws.excluded_columns.includes(column) && !ws.audit_only_columns?.includes(column));
  const portfolioTime = portfolioOrder === 'time_column' && portfolioColumns.includes(portfolioClock) ? portfolioClock : '';
  const eligiblePortfolioAssets = ws.numeric_columns.filter((column) => portfolioColumns.includes(column) && column !== portfolioTime);
  const selectedPortfolioAssets = portfolioAssets.filter((column) => eligiblePortfolioAssets.includes(column));
  const portfolioEstimation = Array.isArray(optRes?.return_estimation?.asset_columns) ? optRes.return_estimation : undefined;
  const simRes = studioCache.s08_simulate?.simulation ?? null;
  const simulationColumns = numericForecastColumns.filter((column) => !ws.protected_engineered_columns?.includes(column));
  const simulationTarget = simulationColumns.includes(targetCol) ? targetCol : simulationColumns[0] ?? '';
  const [simHorizon, setSimHorizon] = useState(12);
  const [simSeed, setSimSeed] = useState(42);
  const [simDraws, setSimDraws] = useState(3000);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const runForecast = async () => {
    setBusy(true); setErr(null);
    try {
      const res = await apiPost<ForecastResponse>('/api/workbench/s08/forecast', {
        target_col: forecastTarget, order: forecastOrder,
        time_col: forecastOrder === 'time_column' ? selectedForecastTime : null,
        horizon, deep_arch: deepArch, epochs: 25, interval_calibration_origins: calibrationOrigins,
        interval_evaluation_origins: evaluationOrigins, confidence_level: forecastConfidence,
      });
      onSync(res.state);
      setStudioResult('s08_forecast', res);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  return (
    <div>
      <div className="studio-hero">
        <div>
          <div className="row" style={{ gap: 8, alignItems: 'center' }}>
            <h1>08 · Forecasting, Causal Inference, Optimization &amp; Simulation</h1>
            <StudioHelpButton section="studio-08" onOpenHelp={openHelp} title="Open Chapter 08: ARIMA/TFT Forecasting, Doubly Robust AIPW Causal ATE, Markowitz & Monte Carlo" />
          </div>
          <p>Forecast a time series, estimate causal effects, optimize a portfolio, or simulate uncertainty.</p>
        </div>
        <ProvenancePill ws={ws} />
      </div>
      {err && <div className="alert alert-error" role="alert">{err}</div>}
      <LiveChartGenerator studioId="08" ws={ws} studioCache={studioCache} />
      <div className="tabs">
        <button className={`tab-btn ${tab === 'forecast' ? 'active' : ''}`} onClick={() => setTab('forecast')}>Deep &amp; Classical Forecasting</button>
        <button className={`tab-btn ${tab === 'causal' ? 'active' : ''}`} onClick={() => setTab('causal')}>Causal Inference (ATE/AIPW)</button>
        <button className={`tab-btn ${tab === 'opt' ? 'active' : ''}`} onClick={() => setTab('opt')}>Portfolio Optimization</button>
        <button className={`tab-btn ${tab === 'sim' ? 'active' : ''}`} onClick={() => setTab('sim')}>Monte Carlo Simulation</button>
      </div>

      {tab === 'forecast' && (
        <div className="card">
          {ws.split_lock?.active && (
            <p role="status">Forecasting uses its own chronological evaluation. Open Split Lock and choose Unlock Split before forecasting. Unlocking clears models fitted under the split.</p>
          )}
          <div className="row" style={{ marginBottom: 14 }}>
            <label className="field">Target Series
              <select value={forecastTarget} onChange={(e) => setTargetCol(e.target.value)}>
                {numericForecastColumns.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
            <label className="field">Forecast order
              <select value={forecastOrder} onChange={(e) => setForecastOrder(e.target.value as typeof forecastOrder)}>
                <option value="">Choose an order</option>
                <option value="row_order">Study row order</option>
                <option value="time_column">Time column</option>
              </select>
            </label>
            {forecastOrder === 'time_column' && (
              <label className="field">Time column
                <select value={selectedForecastTime} onChange={(e) => setForecastTime(e.target.value)}>
                  <option value="">Choose a column</option>
                  {forecastColumns.filter((c) => c !== forecastTarget).map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </label>
            )}
            <label className="field">Deep Forecaster Architecture
              <select value={deepArch} onChange={(e) => setDeepArch(e.target.value)}>
                <option value="tft">TFT — Temporal Fusion Transformer quantile head</option>
                <option value="nbeats">N-BEATS — Doubly Residual Trend + Fourier Stacks</option>
                <option value="patchtst">PatchTST — Patch Token Self-Attention</option>
                <option value="lstm">LSTM Recurrent Sequence</option>
              </select>
            </label>
            <label className="field">Horizon
              <input type="number" min={3} max={60} value={horizon} onChange={(e) => setHorizon(Number(e.target.value))} style={{ width: 85 }} />
            </label>
            <label className="field">Nominal interval level
              <select value={forecastConfidence} onChange={(e) => setForecastConfidence(Number(e.target.value))}>
                {[0.8, 0.9, 0.95].map((level) => <option key={level} value={level}>{percent(level)}</option>)}
              </select>
            </label>
            <label className="field">Interval calibration origins
              <select value={calibrationOrigins} onChange={(e) => setCalibrationOrigins(Number(e.target.value))}>
                <option value={0}>Off</option>
                <option value={20}>20</option>
                <option value={30}>30</option>
                <option value={40}>40</option>
              </select>
            </label>
            <label className="field">Evaluation windows
              <select value={evaluationOrigins} onChange={(e) => setEvaluationOrigins(Number(e.target.value))}>
                {[1, 3, 5, 10].map((count) => <option key={count} value={count}>{count}</option>)}
              </select>
            </label>
            <button className="btn btn-primary" disabled={busy || ws.split_lock?.active || !forecastTarget || !forecastOrder || (forecastOrder === 'time_column' && !selectedForecastTime)} onClick={runForecast}>
              {busy ? <span className="spinner" /> : null} Forecast Now
            </button>
          </div>
          {!ws.split_lock?.active && foreRes && (
            <>
              {foreRes.time_axis && <p>{foreRes.time_axis.rows_used.toLocaleString()} of {foreRes.time_axis.rows_available.toLocaleString()} study rows ordered by {foreRes.time_axis.column || 'row position'}. Cadence {foreRes.time_axis.cadence || 'unavailable'}.</p>}
              {deepExecution && (
                <p>Requested {deepExecution.requested_architecture} · Executed {deepExecution.executed_architecture} · Backend {deepExecution.backend}
                  {deepExecution.fallback_reason ? ` · Fallback: ${deepExecution.fallback_reason.replace(/_/g, ' ')}` : ''}</p>
              )}
              <ForecastFanSVG
                history={foreRes.history || []} forecast={foreRes.deep_forecast || []}
                title={deepExecution ? `Deep forecast · ${deepExecution.executed_architecture}` : undefined}
              />
              {deepIntervals && (
                <p>Nominal interval {percent(deepIntervals.nominal_level)}. Coverage is estimated on later observations when available.
                  {deepIntervals.quantile_levels ? ` Head quantiles ${deepIntervals.quantile_levels.map(percent).join(', ')}.` : ''}
                  {deepIntervals.model_refit_after_calibration ? ' The recursive model was refitted after calibration.' : ''}</p>
              )}
              <div style={{ marginTop: 12 }}>
                <SimpleTable rows={(foreRes.deep_forecast || []).map((point, i) => {
                  const lead = deepIntervals?.by_lead[i];
                  return lead ? {
                    ...point,
                    'Interval method': intervalNames[lead.method] || lead.method,
                    'Calibration outcomes': lead.calibration_outcomes,
                    'Required rank': lead.required_rank,
                    'Calibration status': lead.calibration_status.replace(/_/g, ' '),
                  } : point;
                })} />
              </div>
              {classical?.forecast && (
                <div style={{ marginTop: 16 }}>
                  <ForecastFanSVG history={foreRes.history || []} forecast={classical.forecast}
                    title={classicalTitle} />
                </div>
              )}
              {forecastComparison?.status === 'evaluated' && (
                <div style={{ marginTop: 16 }}>
                  <p>Common post-selection evaluation across {forecastComparison.scored_origins} of {forecastComparison.requested_origins} windows and {forecastComparison.paired_observed_outcomes} paired outcomes. Interval hit rates and widths use outcomes with both bands available.</p>
                  <SimpleTable rows={(forecastComparison.by_lead || []).map((lead) => ({
                    Lead: lead.lead,
                    Outcomes: lead.paired_observed_outcomes,
                    'Paired intervals': lead.paired_interval_outcomes,
                    'Classical MAE': numberOrDash(lead.classical.mae),
                    'Deep MAE': numberOrDash(lead.deep.mae),
                    'Classical coverage': percent(lead.classical.coverage),
                    'Deep coverage': percent(lead.deep.coverage),
                    'Classical width': numberOrDash(lead.classical.mean_width),
                    'Deep width': numberOrDash(lead.deep.mean_width),
                  }))} />
                </div>
              )}
              {forecastComparison && forecastComparison.status !== 'evaluated' && (
                <p>Common post-selection evaluation unavailable ({forecastComparison.status.replace(/_/g, ' ')}).</p>
              )}
              {calibration?.status === 'applied' && (
                <div style={{ marginTop: 16 }}>
                  {evaluation && (
                    <p>Observed coverage {percent(evaluation.calibrated_coverage)} across {evaluation.observed_outcomes} outcomes in {evaluation.scored_origins ?? 1} of {evaluation.requested_origins ?? 1} evaluation windows.</p>
                  )}
                  {evaluation?.by_lead && evaluation.observed_outcomes > 0 && (
                    <SimpleTable rows={evaluation.by_lead.map((lead) => ({
                      Lead: lead.lead,
                      Outcomes: lead.observed_outcomes,
                      Calibrated: percent(lead.calibrated_coverage),
                      'Paired outcomes': lead.native_coverage_count,
                      'Paired calibrated': percent(lead.paired_calibrated_coverage),
                      'Paired native': percent(lead.native_coverage),
                    }))} />
                  )}
                </div>
              )}
              {heuristicNativeBands && (
                <div style={{ marginTop: 16 }}>
                  <p>Classical native ML bands use a heuristic scale. Coverage is not guaranteed.</p>
                </div>
              )}
              {calibration && !['disabled', 'applied'].includes(calibration.status) && (
                <p>Calibration unavailable. The champion retains its native intervals.</p>
              )}
            </>
          )}
        </div>
      )}

      {tab === 'causal' && (
        <div className="card">
          <form aria-label="Causal analysis" method="post" onSubmit={async (event) => {
            event.preventDefault();
            const selected = adjustmentColumns.filter((column) => adjustmentOptions.includes(column));
            if (!isDid && adjustmentMode === 'columns' && (selected.length === 0 || selected.length !== adjustmentColumns.length)) {
              setErr('Choose at least one available pre-treatment adjustment column.');
              return;
            }
            setBusy(true); setErr(null);
            try {
              const r = await apiPost<CausalResponse>('/api/workbench/s08/causal', {
                treatment_col: treatCol,
                outcome_col: outCol,
                method: causalMethod,
                ...(isDid ? { post_col: postCol, cluster_col: causalCluster } : {
                  confounders: adjustmentMode === 'columns' ? selected : [],
                }),
              });
              if (r.state) onSync(r.state);
              setStudioResult('s08_causal', r);
            } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
          }}>
          <div className="row" style={{ marginBottom: 12 }}>
            <label className="field">Causal method
              <select name="method" value={causalMethod} onChange={(event) => setCausalMethod(event.target.value)}>
                <option value="aipw">Adjusted treatment effect (AIPW)</option>
                <option value="clustered_did">Clustered difference-in-differences</option>
              </select>
            </label>
            <label className="field" htmlFor="s08-treatment">Treatment
              <select id="s08-treatment" name="treatment" required aria-describedby="s08-treatment-hint"
                value={causalValueCols.includes(treatCol) ? treatCol : ''} onChange={(e) => {
                  const column = e.target.value;
                  setTreatCol(column);
                  setAdjustmentColumns((current) => current.filter((entry) => entry !== column));
                }}>
                <option value="">Select a column</option>
                {causalValueCols.filter((column) => column !== outCol).map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
            <label className="field">Outcome
              <select name="outcome" required value={causalValueCols.includes(outCol) ? outCol : ''} onChange={(e) => {
                const column = e.target.value;
                setOutCol(column);
                setAdjustmentColumns((current) => current.filter((entry) => entry !== column));
              }}>
                <option value="">Select a column</option>
                {causalValueCols.filter((column) => column !== treatCol && ws.numeric_columns.includes(column))
                  .map((column) => <option key={column} value={column}>{column}</option>)}
              </select>
            </label>
            {isDid && (
              <>
                <label className="field">Post-period indicator (0 or 1)
                  <select name="period" required value={postCol} onChange={(event) => setPostCol(event.target.value)}>
                    <option value="">Select a column</option>
                    {causalStudyCols.filter((column) => column !== causalCluster && column !== treatCol && column !== outCol
                      && column !== ws.split_lock?.row_id_col
                      && (!splitControls.has(column) || column === ws.split_lock?.time_col))
                      .map((column) => <option key={column} value={column}>{column}</option>)}
                  </select>
                </label>
                <label className="field">Independent cluster ID
                  <select name="cluster" required value={causalCluster} onChange={(event) => setCausalCluster(event.target.value)}>
                    <option value="">Select a column</option>
                    {causalStudyCols.filter((column) => column !== postCol && column !== treatCol && column !== outCol
                      && column !== ws.split_lock?.row_id_col
                      && (!splitControls.has(column) || column === ws.split_lock?.group_col))
                      .map((column) => <option key={column} value={column}>{column}</option>)}
                  </select>
                </label>
              </>
            )}
          </div>
          <p id="s08-treatment-hint">Use a treatment column coded 0 (control) and 1 (treated), with both groups present.</p>
          {isDid ? <p>Use a binary treatment group that stays fixed within each cluster. Interpreting the estimate as causal requires parallel trends, no anticipation, and no spillovers.</p> : (
            <fieldset aria-describedby="s08-adjustment-hint">
              <legend>Adjustment design</legend>
              <p id="s08-adjustment-hint">Choose measured common causes from before treatment. Causal interpretation requires comparable treatment groups after adjustment.</p>
              <label className="row" style={{ minBlockSize: '2.75rem' }}>
                <input name="adjustment-mode" type="radio" required checked={adjustmentMode === 'none'}
                  onChange={() => setAdjustmentMode('none')} />
                No adjustment
              </label>
              <label className="row" style={{ minBlockSize: '2.75rem' }}>
                <input name="adjustment-mode" type="radio" required checked={adjustmentMode === 'columns'}
                  onChange={() => setAdjustmentMode('columns')} />
                Choose pre-treatment columns
              </label>
              {adjustmentMode === 'columns' && (
                <fieldset style={{ maxBlockSize: '14rem', overflow: 'auto', marginBlockStart: '0.5rem' }}>
                  <legend>Pre-treatment adjustment columns</legend>
                  {adjustmentOptions.length === 0 && <p>No eligible columns are available.</p>}
                  {adjustmentOptions.map((column) => (
                    <label key={column} className="row" style={{ minBlockSize: '2.75rem' }}>
                      <input type="checkbox" name="adjustment-column" value={column}
                        checked={adjustmentColumns.includes(column)} onChange={(event) => {
                          const checked = event.target.checked;
                          setAdjustmentColumns((current) => checked ? [...current, column] : current.filter((name) => name !== column));
                        }} />
                      {column}
                    </label>
                  ))}
                </fieldset>
              )}
            </fieldset>
          )}
          <button className="btn btn-primary" type="submit" disabled={busy || !ws.has_dataset}>
            {isDid ? 'Estimate Clustered DiD' : 'Estimate Causal ATE'}
          </button>
          </form>
          {causalRes && (
            <>
              {causalDesign && causalDesign.adjustment !== 'not_applicable' && (
                <p>Adjustment {causalDesign.adjustment_columns.length ? causalDesign.adjustment_columns.join(', ') : 'none'}.</p>
              )}
              {causalCounts && (
                <p>Used {causalCounts.n_complete} of {causalCounts.n_input} study rows. Excluded {causalCounts.n_excluded_missing} rows with missing values.</p>
              )}
              {causalRes.details?.nuisance_fit_scope && (
                <p>{causalRes.details.nuisance_fit_scope === 'cross_fitted_complete_cases'
                  ? 'Nuisance models were fitted out of fold.'
                  : 'Nuisance models were fitted in sample.'}</p>
              )}
              {causalOverlap && causalOverlap.status !== 'no_confounders' && (
                <p>{causalOverlap.n_outside_common_support ?? 0} rows outside the overlapping estimated propensity ranges.</p>
              )}
              {causalAssumptions && (
                <div>
                  <h3>Identification assumptions</h3>
                  <ul>{causalAssumptions.map((assumption) => <li key={assumption}>{assumption}</li>)}</ul>
                </div>
              )}
              {typeof causalRes.did_estimate === 'number' ? (
                <p>Difference-in-differences estimate {causalRes.did_estimate.toFixed(4)}. {causalRes.inference_status === 'estimated' ? 'Clustered inference estimated.' : 'Clustered inference unavailable.'}</p>
              ) : <div className="grid-2" style={{ marginBottom: 12 }}>
                <BarChartSVG
                  title="Causal Average Treatment Effect (ATE) & Refutation Checks"
                  horizontal
                  items={[
                    ...(typeof causalRes.ate === 'number' && Number.isFinite(causalRes.ate)
                      ? [{ label: `Primary ATE (${String(causalRes.method || 'AIPW').toUpperCase()})`, value: causalRes.ate, color: '#38bdf8' }]
                      : []),
                    ...Object.entries((causalRes.refutations as Record<string, Record<string, unknown>>) || {}).flatMap(([name, refObj]) => {
                      const est = Number(refObj?.estimated_ate ?? NaN);
                      return Number.isFinite(est)
                        ? [{ label: `Refutation: ${name}`, value: est, color: refObj?.passed ? '#34d399' : '#fbbf24' }]
                        : [];
                    }),
                  ]}
                />
                {typeof causalRes.cate_summary === 'object' && causalRes.cate_summary !== null && (
                  <BarChartSVG
                    title="Heterogeneous Treatment Effect (CATE) Quantiles"
                    items={(['min', 'p25', 'median', 'mean', 'p75', 'max'] as const).flatMap((k) => {
                      const v = Number((causalRes.cate_summary as Record<string, unknown>)[k] ?? NaN);
                      return Number.isFinite(v) ? [{ label: k.toUpperCase(), value: v, color: v >= 0 ? '#34d399' : '#f87171' }] : [];
                    })}
                    height={195}
                  />
                )}
              </div>}
              <pre className="code-block">{JSON.stringify(causalRes, null, 2)}</pre>
            </>
          )}
        </div>
      )}

      {tab === 'opt' && (
        <div className="card">
          <div className="grid-2" style={{ marginBottom: 14 }}>
            <label className="field">Asset columns
              <select multiple value={selectedPortfolioAssets} onChange={(event) =>
                setPortfolioAssets(Array.from(event.currentTarget.selectedOptions, (option) => option.value))
              }>
                {eligiblePortfolioAssets.map((column) => <option key={column} value={column}>{column}</option>)}
              </select>
            </label>
            <div>
              <label className="field">Asset input
                <select value={portfolioInput} onChange={(event) => setPortfolioInput(event.target.value as typeof portfolioInput)}>
                  <option value="">Select prices or returns</option>
                  <option value="prices">Positive prices in comparable currency</option>
                  <option value="returns">Comparable one-period simple returns</option>
                </select>
              </label>
              {portfolioInput === 'returns' && <label className="field">Return units
                <select value={portfolioUnit} onChange={(event) => setPortfolioUnit(event.target.value as typeof portfolioUnit)}>
                  <option value="">Select return units</option>
                  <option value="fraction">Fraction (0.01 means 1%)</option>
                  <option value="percent">Percentage points (1 means 1%)</option>
                </select>
              </label>}
              <label className="field">Observation order
                <select value={portfolioOrder} onChange={(event) => setPortfolioOrder(event.target.value as typeof portfolioOrder)}>
                  <option value="">Select observation order</option>
                  <option value="time_column">Sort by a time column</option>
                  <option value="row_order">Use existing dataset row order</option>
                </select>
              </label>
              {portfolioOrder === 'time_column' && <label className="field">Portfolio time column
                <select value={portfolioTime} onChange={(event) => setPortfolioClock(event.target.value)}>
                  <option value="">Select time column</option>
                  {portfolioColumns.map((column) => <option key={column} value={column}>{column}</option>)}
                </select>
              </label>}
              <label className="field">Covariance estimator
                <select value={portfolioCovariance} onChange={(event) => setPortfolioCovariance(event.target.value as typeof portfolioCovariance)}>
                  <option value="sample_covariance">Sample covariance</option>
                  <option value="ledoit_wolf">Ledoit–Wolf shrinkage</option>
                </select>
              </label>
            </div>
          </div>
          <button className="btn btn-primary" disabled={
            busy || !ws.has_dataset || selectedPortfolioAssets.length < 2 || !portfolioInput || !portfolioOrder
            || (portfolioOrder === 'time_column' && !portfolioTime) || (portfolioInput === 'returns' && !portfolioUnit)
          } onClick={async () => {
            setBusy(true); setErr(null);
            try {
              const r = await apiPost<OptimizeResponse>('/api/workbench/s08/optimize', {
                asset_cols: selectedPortfolioAssets,
                input_mode: portfolioInput,
                order: portfolioOrder,
                time_col: portfolioTime || null,
                input_return_unit: portfolioInput === 'returns' ? portfolioUnit : null,
                covariance_estimator: portfolioCovariance,
              });
              if (r.state) onSync(r.state);
              setStudioResult('s08_optimize', r);
            } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
          }}>Run Markowitz Mean-Variance Portfolio Optimizer</button>
          {optRes && (
            <div style={{ marginTop: 12 }}>
              {portfolioEstimation && (
                <p>
                  {portfolioEstimation.n_intervals} of {portfolioEstimation.n_candidate_intervals} return intervals used for{' '}
                  {portfolioEstimation.asset_columns.join(', ')}.
                  {' '}{portfolioEstimation.n_invalid_intervals} missing or invalid and {portfolioEstimation.n_irregular_intervals} off cadence.
                  {' '}Ordered by {portfolioEstimation.time_column || 'dataset rows'}
                  {portfolioEstimation.cadence ? ` (${portfolioEstimation.cadence})` : ''}.
                  {' '}Used range {portfolioEstimation.used_time_start} to {portfolioEstimation.used_time_end}.
                  {' '}{portfolioEstimation.covariance_method === 'ledoit_wolf_2004' ? 'Ledoit–Wolf covariance.' : 'Sample covariance.'}
                  {' '}Expected return and volatility are fractions per observation period.
                </p>
              )}
              {typeof optRes.solution === 'object' && optRes.solution !== null && (
                <div style={{ marginBottom: 12 }}>
                  <BarChartSVG
                    title="Optimal Markowitz Portfolio Allocation Weights"
                    horizontal
                    items={Object.entries(optRes.solution as Record<string, unknown>).flatMap(([asset, weight]) =>
                      typeof weight === 'number' && Number.isFinite(weight)
                        ? [{ label: asset, value: weight, color: '#34d399' }]
                        : [],
                    )}
                  />
                </div>
              )}
              <pre className="code-block">{JSON.stringify(optRes, null, 2)}</pre>
            </div>
          )}
        </div>
      )}

      {tab === 'sim' && (
        <div className="card">
          <div className="row" style={{ marginBottom: 12 }}>
            <label>Scenario target <select value={simulationTarget} onChange={(e) => setTargetCol(e.target.value)}>
              {simulationColumns.map((c) => <option key={c} value={c}>{c}</option>)}
            </select></label>
            <label>Horizon (scenario steps) <input type="number" min={1} max={120} value={simHorizon} onChange={(e) => setSimHorizon(Number(e.target.value))} /></label>
            <label>Draws <input type="number" min={200} max={25000} value={simDraws} onChange={(e) => setSimDraws(Number(e.target.value))} /></label>
            <label>Seed <input type="number" min={0} max={4294967295} value={simSeed} onChange={(e) => setSimSeed(Number(e.target.value))} /></label>
            <button className="btn btn-primary" disabled={busy || !simulationTarget || !Number.isInteger(simHorizon) || simHorizon < 1 || simHorizon > 120
              || !Number.isInteger(simDraws) || simDraws < 200 || simDraws > 25000 || !Number.isInteger(simSeed) || simSeed < 0 || simSeed > 4294967295} onClick={async () => {
              setBusy(true); setErr(null);
              try {
                const r = await apiPost<SimulateResponse>('/api/workbench/s08/simulate', { target_col: simulationTarget, n_simulations: simDraws, horizon_steps: simHorizon, seed: simSeed });
                if (r.state) onSync(r.state);
                setStudioResult('s08_simulate', r);
              } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
            }}>Run {simDraws.toLocaleString()}-Trial Monte Carlo</button>
          </div>
          {simRes && (
            <>
              {simRes.scenario ? (
                <div>
                  <h3>{simRes.scenario.target_column} · {simRes.scenario.horizon_steps} scenario steps</h3>
                  <p>{simRes.n_simulations} draws using {simRes.scenario.sampling}, seed {simRes.scenario.seed}. {simRes.scenario.n_used_rows} of {simRes.scenario.n_source_rows} active study rows supplied finite target values.</p>
                  <p>Outcome = base + √horizon × drift, in target units. Base and drift are independent normal draws.
                    Base mean {simRes.scenario.base_mean}, population SD {simRes.scenario.base_std}. Drift mean 0, SD {simRes.scenario.drift_std}.</p>
                  <p>{simRes.scenario.tail_interpretation} Cutoff {simRes.var_95}, lower-tail mean {simRes.cvar_95}.</p>
                </div>
              ) : <p>Historical simulation. Run again to record the target, horizon, seed and assumptions.</p>}
              <div className="grid-2" style={{ marginBottom: 12 }}>
                {Array.isArray(simRes.histogram) && simRes.histogram.length > 0 ? (
                  <BarChartSVG
                    title="Monte Carlo Simulated Outcome Distribution"
                    items={(simRes.histogram as Array<{ label?: string; count?: number }>).map((b) => ({
                      label: String(b.label ?? ''),
                      value: Number(b.count) || 0,
                      color: '#38bdf8',
                    }))}
                    height={195}
                  />
                ) : null}
                {typeof simRes.percentiles === 'object' && simRes.percentiles !== null && (
                  <BarChartSVG
                    title="Simulated Outcome Percentiles & Tail Risk"
                    items={Object.entries(simRes.percentiles as Record<string, unknown>).flatMap(([pk, pv]) =>
                      typeof pv === 'number' && Number.isFinite(pv)
                        ? [{ label: pk.toUpperCase(), value: pv, color: pk === 'p01' || pk === 'p05' ? '#f87171' : '#34d399' }]
                        : [],
                    )}
                    height={195}
                  />
                )}
              </div>
              <pre className="code-block">{JSON.stringify(simRes, null, 2).slice(0, 2600)}</pre>
            </>
          )}
        </div>
      )}
    </div>
  );
};

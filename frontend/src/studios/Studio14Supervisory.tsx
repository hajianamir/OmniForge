import React, { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Database, FileSpreadsheet, Play, ShieldAlert, TrendingDown, TrendingUp, Wrench } from 'lucide-react';
import { apiDownload, apiGet, apiPost, apiUpload, toErrorMessage } from '../api';
import { BarChartSVG, DivergingDriverBarSVG, SPCControlSVG, SupervisoryTrendSVG } from '../components/Charts';
import { SimpleTable } from '../components/DataGrid';
import { FeatureFreshnessPanel } from '../components/FeatureFreshnessPanel';
import { StudioHelpButton } from '../components/HelpGuideModal';
import { LiveChartGenerator } from '../components/LiveChartGenerator';
import { MathEquationCard } from '../components/MathEquation';
import type {
  ExcelSheetsResponse,
  EquationPayload,
  JsonRow,
  RootCauseReport,
  SQLInspectResponse,
  StateEnvelope,
  SupervisoryAlarm,
  SupervisoryEvaluateResponse,
  SupervisoryEvaluation,
  SupervisoryModelInfo,
  SupervisoryStatusResponse,
  SupervisoryTrainResponse,
  TableInfo,
} from '../studioTypes';
import { ProvenancePill, type StudioProps } from './StudiosPart1';

/**
 * Studio 14 — Live Prediction, Actual-vs-Baseline Evaluation, Configurable Error Tolerance,
 * Multi-Source Connectors (XLSX, SQL, MS Access, Telemetry Sim, Single Probe) & Engineering Supervisory Dashboard.
 */
export const Studio14Supervisory: React.FC<StudioProps> = ({ ws, onSync, studioCache, setStudioResult, openHelp }) => {
  const [models, setModels] = useState<SupervisoryModelInfo[]>([]);
  const [selectedModelId, setSelectedModelId] = useState('');
  const [selectedBaselineId, setSelectedBaselineId] = useState('');
  const [quickMethod, setQuickMethod] = useState('ridge');
  const [quickTarget, setQuickTarget] = useState('');
  const [sourceTab, setSourceTab] = useState<'file' | 'sql' | 'access' | 'sim' | 'single'>('file');

  // Tolerance & Alarm configuration
  const [actualCol, setActualCol] = useState('');
  const [idCol, setIdCol] = useState('');
  const [maxPctErr, setMaxPctErr] = useState(8.0);
  const [maxAbsErr, setMaxAbsErr] = useState<string>('');
  const [maxSigmaZ, setMaxSigmaZ] = useState(2.5);
  const [ratioMin, setRatioMin] = useState(0.85);
  const [ratioMax, setRatioMax] = useState(1.15);
  const [warnFrac, setWarnFrac] = useState(0.75);
  const [maxBatchBreachPct, setMaxBatchBreachPct] = useState(5.0);
  const [minClfAccPct, setMinClfAccPct] = useState(85.0);

  // Source A: File / Multi-sheet Excel
  const [liveFile, setLiveFile] = useState<File | null>(null);
  const [fileSheets, setFileSheets] = useState<string[]>([]);
  const [selectedSheet, setSelectedSheet] = useState('');

  // Source B: SQL Database
  const [sqlUrl, setSqlUrl] = useState('');
  const [sqlTables, setSqlTables] = useState<TableInfo[]>([]);
  const [sqlTable, setSqlTable] = useState('');
  const [sqlQuery, setSqlQuery] = useState('');

  // Source C: MS Access
  const [accessPath, setAccessPath] = useState('');
  const [accessTables, setAccessTables] = useState<TableInfo[]>([]);
  const [accessTable, setAccessTable] = useState('');

  // Source D: Operational Telemetry Simulation
  const [simRows, setSimRows] = useState(80);
  const [simFaultPct, setSimFaultPct] = useState(12.0);
  const [simNoise, setSimNoise] = useState(0.04);

  // Source E: Single Live Operational Reading
  const [singleInputs, setSingleInputs] = useState<Record<string, string>>({});
  const [singleActual, setSingleActual] = useState('');

  // The shared cache is the single source of truth. A separate local copy
  // would survive server invalidation or hide a restored project's result.
  const evalRes = studioCache.s14_supervisory ?? null;
  const exportScored = (format: 'csv' | 'xlsx') => {
    if (!evalRes?.evaluation_id) return;
    const query = new URLSearchParams({ evaluation_id: evalRes.evaluation_id });
    apiDownload(`/api/workbench/s14/export/${format}?${query}`, `omniforge_supervisory_evaluation.${format}`)
      .catch((e: unknown) => setErr(toErrorMessage(e)));
  };
  const setEvalRes = (val: SupervisoryEvaluation) => setStudioResult('s14_supervisory', val);
  // Historical runs are independent of the current evaluation and can outlive
  // its invalidation. Scope the catalog response to its workspace snapshot so
  // an old project's ledger cannot flash after a restore.
  const [historySnapshot, setHistorySnapshot] = useState<{ workspace: StudioProps['ws']; runs: JsonRow[] } | null>(null);
  const history = evalRes?.history ?? (historySnapshot?.workspace === ws ? historySnapshot.runs : []);
  const [alarmFilter, setAlarmFilter] = useState<'ALL' | 'CRITICAL' | 'WARNING'>('ALL');
  const [selectedAlarmIdx, setSelectedAlarmIdx] = useState<number>(0);
  const [previewChampEq, setPreviewChampEq] = useState<EquationPayload | null>(null);
  const [previewBaseEq, setPreviewBaseEq] = useState<EquationPayload | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let current = true;
    // Dataset and model identifiers can be identical in two restored projects,
    // so a new workspace snapshot must also refresh the model catalog.
    setModels([]);
    setPreviewChampEq(null);
    setPreviewBaseEq(null);
    apiGet<SupervisoryStatusResponse>('/api/workbench/s14/models')
      .then((r) => {
        if (!current) return;
        const list = r.models || [];
        setModels(list);
        setHistorySnapshot({ workspace: ws, runs: Array.isArray(r.history) ? r.history : [] });
        setSelectedModelId((selected) => list.some((m) => m.model_id === selected) ? selected : (list[0]?.model_id ?? ''));
        setSelectedBaselineId((selected) => list.some((m) => m.model_id === selected) ? selected : '');
      })
      .catch(() => {});
    return () => { current = false; };
  }, [ws]);

  const selectedModel = models.find((model) => model.model_id === selectedModelId) ?? models[0];
  const eligibleBaselines = selectedModel ? models.filter((model) =>
    model.model_id !== selectedModel.model_id && model.target === selectedModel.target &&
    (!selectedModel.task_type || model.task_type === selectedModel.task_type),
  ) : [];
  const baselineId = eligibleBaselines.some((model) => model.model_id === selectedBaselineId) ? selectedBaselineId : '';
  const availableTargets = ws.targets;
  const trainingTarget = availableTargets.includes(quickTarget) ? quickTarget : (availableTargets.length === 1 ? availableTargets[0] : '');

  useEffect(() => {
    if (!models.length) return;
    const mid = selectedModel?.model_id;
    if (!mid) return;
    let current = true;
    const q = new URLSearchParams();
    q.set('model_id', mid);
    if (baselineId) q.set('baseline_model_id', baselineId);
    apiGet<SupervisoryStatusResponse>(`/api/workbench/s14/equations?${q.toString()}`)
      .then((r) => {
        if (!current) return;
        setPreviewChampEq(r?.champion_equation ?? null);
        setPreviewBaseEq(r?.baseline_equation ?? null);
      })
      .catch(() => {});
    return () => { current = false; };
  }, [selectedModel?.model_id, baselineId, models]);

  const tolPayload = () => ({
    model_id: selectedModel?.model_id || 'active_champion',
    baseline_model_id: baselineId || null,
    actual_col: actualCol.trim() || null,
    id_col: idCol.trim() || null,
    max_pct_error: maxPctErr,
    max_abs_error: maxAbsErr.trim() ? Number(maxAbsErr) : null,
    max_sigma_z: maxSigmaZ,
    baseline_ratio_min: ratioMin,
    baseline_ratio_max: ratioMax,
    warning_fraction: warnFrac,
    max_batch_breach_rate_pct: maxBatchBreachPct,
    min_classification_accuracy_pct: minClfAccPct,
  });

  const handleQuickTrain = async () => {
    setBusy(true); setErr(null); setMsg(null);
    try {
      const res = await apiPost<SupervisoryTrainResponse>('/api/workbench/s14/quick-train', { method: quickMethod, target: trainingTarget, epochs: 15 });
      setModels(res.models || []);
      const newest = (res.models || []).find((m) => m.target === trainingTarget && m.label.includes(res.trained_model ?? '')) || (res.models || [])[0];
      if (newest) setSelectedModelId(newest.model_id);
      onSync(res.state);
      setMsg(`Trained '${res.trained_model}' (${res.metric}=${res.score}) and added to the Supervisory model catalog.`);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLiveFile(file);
    setFileSheets([]); setSelectedSheet('');
    const lower = file.name.toLowerCase();
    if (lower.endsWith('.xlsx') || lower.endsWith('.xls') || lower.endsWith('.xlsm')) {
      try {
        const fd = new FormData();
        fd.append('file', file);
        const info = await apiUpload<ExcelSheetsResponse>('/api/workbench/s01/excel-sheets', fd);
        const sheets: string[] = info.sheets || [];
        setFileSheets(sheets);
        if (sheets.length) setSelectedSheet(sheets[0] ?? '');
      } catch {
        // Fallback single-sheet
      }
    }
    e.target.value = '';
  };

  const evaluateFile = async () => {
    if (!liveFile) return;
    setBusy(true); setErr(null); setMsg(null);
    try {
      const fd = new FormData();
      fd.append('file', liveFile);
      if (selectedSheet) fd.append('sheet_name', selectedSheet);
      const t = tolPayload();
      fd.append('model_id', String(t.model_id));
      if (t.baseline_model_id) fd.append('baseline_model_id', t.baseline_model_id);
      if (t.actual_col) fd.append('actual_col', t.actual_col);
      if (t.id_col) fd.append('id_col', t.id_col);
      fd.append('max_pct_error', String(t.max_pct_error));
      if (t.max_abs_error !== null) fd.append('max_abs_error', String(t.max_abs_error));
      fd.append('max_sigma_z', String(t.max_sigma_z));
      fd.append('baseline_ratio_min', String(t.baseline_ratio_min));
      fd.append('baseline_ratio_max', String(t.baseline_ratio_max));
      fd.append('warning_fraction', String(t.warning_fraction));
      fd.append('max_batch_breach_rate_pct', String(t.max_batch_breach_rate_pct));
      fd.append('min_classification_accuracy_pct', String(t.min_classification_accuracy_pct));
      const res = await apiUpload<SupervisoryEvaluateResponse>('/api/workbench/s14/evaluate-file', fd);
      onSync(res.state); setEvalRes(res);
      setMsg(`Evaluated '${liveFile.name}' — Status: ${res.system_status} (${res.kpis?.breach_count ?? 0} tolerance breaches).`);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const connectDemoSQL = async () => {
    setBusy(true); setErr(null);
    try {
      const info = await apiPost<SQLInspectResponse>('/api/workbench/s01/sql/demo', {});
      setSqlUrl(info.connection_url ?? '');
      setSqlTables(info.tables || []);
      const liveTbl = (info.tables || []).find((t) => t.name.includes('live')) || (info.tables || [])[0];
      if (liveTbl) setSqlTable(liveTbl.name);
      setMsg('Connected to Demo Enterprise SQLite DB — ready to score live_turbine_monitoring_batch!');
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const inspectSQL = async () => {
    if (!sqlUrl.trim()) return;
    setBusy(true); setErr(null);
    try {
      const info = await apiPost<SQLInspectResponse>('/api/workbench/s01/sql/inspect', { connection_url: sqlUrl });
      setSqlTables(info.tables || []);
      if (info.tables?.length) setSqlTable(info.tables[0]?.name ?? '');
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const evaluateSQL = async () => {
    setBusy(true); setErr(null); setMsg(null);
    try {
      const res = await apiPost<SupervisoryEvaluateResponse>('/api/workbench/s14/evaluate-sql', {
        ...tolPayload(),
        connection_url: sqlUrl,
        table_name: sqlQuery.trim() ? null : (sqlTable || null),
        query: sqlQuery.trim() || null,
      });
      onSync(res.state); setEvalRes(res);
      setMsg(`SQL Live Evaluation complete — Status: ${res.system_status} (${res.kpis?.breach_count ?? 0} breaches).`);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const inspectAccess = async () => {
    if (!accessPath.trim()) return;
    setBusy(true); setErr(null);
    try {
      const info = await apiPost<SQLInspectResponse>('/api/workbench/s01/access/inspect', { file_path: accessPath });
      setAccessTables(info.tables || []);
      if (info.tables?.length) setAccessTable(info.tables[0]?.name ?? '');
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const evaluateAccess = async () => {
    setBusy(true); setErr(null); setMsg(null);
    try {
      const res = await apiPost<SupervisoryEvaluateResponse>('/api/workbench/s14/evaluate-access', {
        ...tolPayload(),
        file_path: accessPath,
        table_name: accessTable,
      });
      onSync(res.state); setEvalRes(res);
      setMsg(`MS Access Live Evaluation complete — Status: ${res.system_status}.`);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const evaluateDemoBatch = async () => {
    setBusy(true); setErr(null); setMsg(null);
    try {
      const res = await apiPost<SupervisoryEvaluateResponse>('/api/workbench/s14/evaluate-demo-batch', {
        ...tolPayload(),
        n_rows: simRows,
        inject_fault_pct: simFaultPct,
        noise_scale: simNoise,
      });
      onSync(res.state); setEvalRes(res);
      setMsg(`Supervisory evaluation complete — Status: ${res.system_status} (${res.kpis?.breach_count ?? 0} breaches, ${res.kpis?.warning_count ?? 0} warnings).`);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const evaluateSingle = async () => {
    setBusy(true); setErr(null); setMsg(null);
    try {
      const rec: Record<string, string | number | null> = {};
      singleFeatCols.forEach((column) => {
        const value = singleInputs[column];
        const kind = selectedModel?.input_types?.[column];
        rec[column] = value === undefined || value.trim() === ''
          ? null
          : !kind && ws.numeric_columns.includes(column) && Number.isFinite(Number(value)) ? Number(value) : value;
      });
      const numericOutcome = ws.numeric_columns.includes(selectedModel?.target ?? '');
      const observed = singleActual.trim();
      const res = await apiPost<SupervisoryEvaluateResponse>('/api/workbench/s14/evaluate-single', {
        ...tolPayload(),
        record: rec,
        actual_value: observed ? (numericOutcome && Number.isFinite(Number(observed)) ? Number(observed) : observed) : null,
      });
      onSync(res.state); setEvalRes(res);
      setMsg(`Single reading evaluated — Status: ${res.system_status}.`);
    } catch (e: unknown) { setErr(toErrorMessage(e)); } finally { setBusy(false); }
  };

  const singleFeatCols = selectedModel?.input_columns ?? selectedModel?.feature_cols ?? [];

  const statusKey =
    evalRes?.system_status === 'CRITICAL_ALARM'
      ? 'critical'
      : evalRes?.system_status === 'WARNING'
        ? 'warning'
        : evalRes?.system_status === 'NORMAL' ? 'normal' : 'unavailable';

  const filteredAlarms = (evalRes?.alarms || []).filter((a) =>
    alarmFilter === 'ALL' ? true : String(a.severity || '').toUpperCase().includes(alarmFilter),
  );
  const activeChampEq = evalRes?.champion_equation || previewChampEq;
  const activeBaseEq = evalRes ? evalRes.baseline_equation : previewBaseEq;
  const rootCause = evalRes?.root_cause_analysis || null;
  const bridge = rootCause?.attribution_bridge;
  const signed = (value: number | null | undefined, precision = 4) =>
    typeof value === 'number' && Number.isFinite(value)
      ? `${value >= 0 ? '+' : ''}${value.toFixed(precision)}`
      : 'Unavailable';
  const gainVsBase = evalRes?.kpis?.model_vs_baseline_lift_pct ?? evalRes?.kpis?.mae_improvement_vs_baseline_pct;
  const compliance = evalRes?.kpis?.compliance_rate_pct;
  const complianceText = typeof compliance === 'number' ? `${compliance.toFixed(1)}%` : 'Unavailable';
  const classification = evalRes?.kpis?.task_mode === 'classification';
  const alarmDisplayRows = filteredAlarms.map((a) => ({
    row_id: a.row_id,
    severity: a.severity,
    actual: a.actual,
    predicted: a.predicted,
    baseline_predicted: a.baseline_predicted,
    delta_vs_baseline: a.delta_vs_baseline,
    deviation_direction: a.deviation_direction,
    pct_error: a.pct_error,
    top_increase_drivers: a.top_increase_drivers,
    top_decrease_drivers: a.top_decrease_drivers,
    recommended_fix: a.recommended_fix,
    reason: a.reason,
  }));
  const inspectedAlarm = filteredAlarms[Math.min(selectedAlarmIdx, Math.max(0, filteredAlarms.length - 1))] || null;

  return (
    <div>
      <div className="studio-hero">
        <div>
          <div className="row" style={{ gap: 8, alignItems: 'center' }}>
            <h1>14 · Live Prediction, Reality-vs-Baseline &amp; Supervisory Control-Room Monitor</h1>
            <StudioHelpButton section="studio-14" onOpenHelp={openHelp} title="Open Chapter 14: SPC Z-Scores, Error Tolerance Bands, Alarm Matrix & Live Connectors" />
          </div>
          <p>Select any fitted Baseline, Non-Parametric Analytical Model, AutoML Champion, or Neural Network, connect real operational data from Excel (.xlsx), SQL Databases, or MS Access, enforce permissible error tolerances, trigger automated alerts, and monitor real-time engineering KPIs.</p>
        </div>
        <div className="row">
          <ProvenancePill ws={ws} />
          {evalRes?.evaluation_id && (
            <>
              <button className="btn btn-sm" onClick={() => exportScored('csv')}>Export Scored CSV</button>
              <button className="btn btn-sm" onClick={() => exportScored('xlsx')}>Export Scored XLSX</button>
            </>
          )}
        </div>
      </div>

      {msg && <div className="alert alert-success">{msg}</div>}
      {err && <div className="alert alert-error">{err}</div>}

      <LiveChartGenerator studioId="14" ws={ws} studioCache={studioCache} />
      <FeatureFreshnessPanel />

      {/* 1. MODEL & BASELINE SELECTOR + INLINE QUICK-TRAIN */}
      <div className="card">
        <div className="card-title">
          <span>1. Active Prediction Model &amp; Reference Baseline Selection ({models.length} fitted models ready)</span>
          <span className="badge badge-accent">Supports Baselines · Non-Parametric · AutoML · Neural Networks</span>
        </div>

        <div className="grid-2" style={{ marginBottom: 12 }}>
          <label className="field">Primary Evaluation Model (Baseline / AutoML / Deep Learning)
            <select value={selectedModelId} onChange={(e) => { setSelectedModelId(e.target.value); setSelectedBaselineId(''); setActualCol(''); }}>
              {models.length === 0 && <option value="">No models trained yet — use Quick-Train below or run Studio 03 / 06</option>}
              {models.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  [{m.family}] {m.label} ({m.n_features} features)
                </option>
              ))}
            </select>
          </label>
          <label className="field">Comparison Reference Baseline (Auto-selected if blank)
            <select value={baselineId} onChange={(e) => setSelectedBaselineId(e.target.value)}>
              <option value="">Select fitted baseline automatically</option>
              {eligibleBaselines.map((m) => (
                <option key={m.model_id} value={m.model_id}>[{m.family}] {m.label}</option>
              ))}
            </select>
          </label>
        </div>

        <div className="row" style={{ padding: 10, background: 'var(--bg)', borderRadius: 8, border: '1px solid var(--border)' }}>
          <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-muted)' }}>Quick-train one model</span>
          <select value={quickMethod} onChange={(e) => setQuickMethod(e.target.value)}>
            <optgroup label="Baseline models">
              <option value="ridge">Linear Baseline (Ridge / Logistic)</option>
              <option value="decision_stump">Decision Stump Baseline</option>
            </optgroup>
            <optgroup label="Non-Parametric Analytical Models">
              <option value="gam_spline">Penalized B-Spline GAM (Non-Parametric)</option>
              <option value="nadaraya_watson">Nadaraya-Watson Kernel Estimator</option>
            </optgroup>
            <optgroup label="Tree Ensembles">
              <option value="random_forest">Random Forest Ensemble</option>
              <option value="gradient_boosting">Gradient Boosting</option>
            </optgroup>
            <optgroup label="Neural Networks / Deep Learning">
              <option value="tabnet">TabNet Neural Network</option>
              <option value="resnet_tabular">ResNet-Tabular Neural Network</option>
              <option value="ft_transformer">FT-Transformer Neural Network</option>
              <option value="mlp">Residual MLP Neural Network</option>
            </optgroup>
          </select>
          <label className="field">Training outcome
            <select value={trainingTarget} onChange={(event) => setQuickTarget(event.target.value)}>
              <option value="">Select an outcome</option>
              {availableTargets.map((target) => <option key={target} value={target}>{target}</option>)}
            </select>
          </label>
          <button className="btn btn-primary btn-sm" disabled={busy || !ws.has_dataset || !trainingTarget} onClick={handleQuickTrain}>
            {busy ? <span className="spinner" /> : null} Quick-Train &amp; Select Model
          </button>
        </div>
      </div>

      {/* 1B. EXACT GOVERNING MATHEMATICAL EQUATIONS USED BY MONITORING (CHAMPION & BASELINE) */}
      {(activeChampEq || activeBaseEq) && (
        <div className="card" style={{ borderLeft: '3px solid var(--accent)' }}>
          <div className="card-title">
            <span>Active Governing Mathematical Relationships (Monitoring Champion vs. Reference Baseline)</span>
            <span className="badge badge-accent">Portable External Equations (Python · Excel · SQL · MATLAB)</span>
          </div>
          <p style={{ margin: '0 0 12px', fontSize: 12.5, color: 'var(--text-muted)' }}>
            Each model card identifies the equation type. For a surrogate, check the measured fidelity and its evaluation cohort before using an exported formula.
          </p>
          {activeChampEq && (
            <div style={{ marginBottom: activeBaseEq ? 12 : 0 }}>
              <MathEquationCard
                defaultOpenCode
                eq={{
                  ...activeChampEq,
                  model_name: activeChampEq.model_name || 'Monitoring Champion',
                  acceptance_status: 'ACTIVE MONITORING CHAMPION',
                }}
              />
            </div>
          )}
          {activeBaseEq && (
            <div>
              <MathEquationCard
                eq={{
                  ...activeBaseEq,
                  model_name: activeBaseEq.model_name || 'Reference Baseline',
                  acceptance_status: 'REFERENCE BASELINE EQUATION',
                }}
              />
            </div>
          )}
        </div>
      )}

      {/* 2. CONFIGURABLE PERMISSIBLE ERROR TOLERANCE & ALARM RULES */}
      <div className="card">
        <div className="card-title">
          <span>2. Permissible Error Tolerance Limits &amp; Automated Alarm Rules</span>
          <span className="badge badge-amber">Engineering Tolerance Gate</span>
        </div>
        <div className="grid-4" style={{ marginBottom: 10 }}>
          <label className="field">Max Permissible % Error
            <input type="number" step={0.5} min={0.1} max={500} value={maxPctErr} onChange={(e) => setMaxPctErr(Number(e.target.value))} />
          </label>
          <label className="field">Max Absolute Error (optional)
            <input type="number" step={0.5} placeholder="Auto / Disabled" value={maxAbsErr} onChange={(e) => setMaxAbsErr(e.target.value)} />
          </label>
          <label className="field">SPC Control Limit (±σ Z-Score)
            <input type="number" step={0.1} min={1.0} max={6.0} value={maxSigmaZ} onChange={(e) => setMaxSigmaZ(Number(e.target.value))} />
          </label>
          <label className="field">Early Warning Fraction (of limit)
            <input type="number" step={0.05} min={0.3} max={0.99} value={warnFrac} onChange={(e) => setWarnFrac(Number(e.target.value))} />
          </label>
        </div>
        <div className="grid-4">
          <label className="field">Actual / Baseline Min Ratio
            <input type="number" step={0.05} min={0.1} max={1.5} value={ratioMin} onChange={(e) => setRatioMin(Number(e.target.value))} />
          </label>
          <label className="field">Actual / Baseline Max Ratio
            <input type="number" step={0.05} min={0.5} max={5.0} value={ratioMax} onChange={(e) => setRatioMax(Number(e.target.value))} />
          </label>
          <label className="field">Batch Breach Rate Alarm (%)
            <input type="number" step={0.5} min={0} max={100} value={maxBatchBreachPct} onChange={(e) => setMaxBatchBreachPct(Number(e.target.value))} />
          </label>
          <label className="field">Actual Ground-Truth Column
            <input type="text" placeholder={selectedModel?.target || 'Use the fitted model outcome'} value={actualCol} onChange={(e) => setActualCol(e.target.value)} />
          </label>
        </div>
        <div className="grid-2" style={{ marginTop: 10 }}>
          <label className="field">Record / Asset ID Column (optional)
            <input type="text" placeholder="e.g., asset_id, turbine_id, timestamp" value={idCol} onChange={(e) => setIdCol(e.target.value)} />
          </label>
          <label className="field">Min Classification Accuracy Alarm (%)
            <input type="number" step={1} min={10} max={100} value={minClfAccPct} onChange={(e) => setMinClfAccPct(Number(e.target.value))} />
          </label>
        </div>
      </div>

      {/* 3. LIVE OPERATIONAL DATA SOURCE CONNECTORS */}
      <div className="card">
        <div className="card-title">3. Connect Live / Real-World Operational Data</div>
        <div className="tabs" style={{ marginBottom: 12 }}>
          <button className={`tab-btn ${sourceTab === 'file' ? 'active' : ''}`} onClick={() => setSourceTab('file')}><FileSpreadsheet size={13} style={{ verticalAlign: -2 }} /> Excel (.xlsx) / CSV</button>
          <button className={`tab-btn ${sourceTab === 'sql' ? 'active' : ''}`} onClick={() => setSourceTab('sql')}><Database size={13} style={{ verticalAlign: -2 }} /> SQL Database</button>
          <button className={`tab-btn ${sourceTab === 'access' ? 'active' : ''}`} onClick={() => setSourceTab('access')}>MS Access (.accdb / .mdb)</button>
          <button className={`tab-btn ${sourceTab === 'sim' ? 'active' : ''}`} onClick={() => setSourceTab('sim')}><Play size={13} style={{ verticalAlign: -2 }} /> Live Telemetry Simulator</button>
          <button className={`tab-btn ${sourceTab === 'single' ? 'active' : ''}`} onClick={() => setSourceTab('single')}>Single Reading Probe</button>
        </div>

        {sourceTab === 'file' && (
          <div>
            <div className="row" style={{ gap: 10, marginBottom: 10 }}>
              <label className="btn" style={{ cursor: 'pointer' }}>
                Select Live .xlsx / .csv / .parquet File
                <input type="file" accept=".xlsx,.xls,.xlsm,.csv,.tsv,.parquet,.json" onChange={handleFileChange} style={{ display: 'none' }} />
              </label>
              {liveFile && <span className="badge badge-accent">{liveFile.name}</span>}
              {fileSheets.length > 0 && (
                <select value={selectedSheet} onChange={(e) => setSelectedSheet(e.target.value)}>
                  {fileSheets.map((s) => <option key={s} value={s}>Sheet: {s}</option>)}
                </select>
              )}
              <button className="btn btn-primary" disabled={busy || !liveFile || !models.length} onClick={evaluateFile}>
                {busy ? <span className="spinner" /> : null} Evaluate File &amp; Check Tolerances
              </button>
            </div>
          </div>
        )}

        {sourceTab === 'sql' && (
          <div>
            <div className="row" style={{ marginBottom: 10 }}>
              <button className="btn btn-success btn-sm" disabled={busy} onClick={connectDemoSQL}>1-Click Connect Demo Enterprise SQLite DB</button>
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>Score live operational batches directly from PostgreSQL, SQL Server, MySQL, Oracle, or SQLite.</span>
            </div>
            <div className="grid-2" style={{ marginBottom: 10 }}>
              <label className="field">SQLAlchemy Connection URL
                <input type="text" placeholder="sqlite:///... or postgresql://user:pass@host/db" value={sqlUrl} onChange={(e) => setSqlUrl(e.target.value)} />
              </label>
              <div className="row" style={{ alignItems: 'flex-end' }}>
                <button className="btn" disabled={busy || !sqlUrl.trim()} onClick={inspectSQL}>Inspect Tables</button>
                {sqlTables.length > 0 && (
                  <select value={sqlTable} onChange={(e) => setSqlTable(e.target.value)} style={{ flex: 1 }}>
                    {sqlTables.map((t) => <option key={t.name} value={t.name}>{t.name} ({t.row_count ?? '?'} rows)</option>)}
                  </select>
                )}
              </div>
            </div>
            <label className="field" style={{ marginBottom: 10 }}>Optional Read-Only SELECT Query
              <input type="text" placeholder="SELECT * FROM live_turbine_monitoring_batch" value={sqlQuery} onChange={(e) => setSqlQuery(e.target.value)} />
            </label>
            <button className="btn btn-primary" disabled={busy || !sqlUrl.trim() || !models.length} onClick={evaluateSQL}>
              {busy ? <span className="spinner" /> : null} Fetch SQL Batch &amp; Evaluate Tolerances
            </button>
          </div>
        )}

        {sourceTab === 'access' && (
          <div>
            <div className="grid-2" style={{ marginBottom: 10 }}>
              <label className="field">MS Access Database Path (.accdb / .mdb)
                <input type="text" placeholder="C:\\Plant\\live_sensors.accdb" value={accessPath} onChange={(e) => setAccessPath(e.target.value)} />
              </label>
              <div className="row" style={{ alignItems: 'flex-end' }}>
                <button className="btn" disabled={busy || !accessPath.trim()} onClick={inspectAccess}>Inspect Tables</button>
                {accessTables.length > 0 && (
                  <select value={accessTable} onChange={(e) => setAccessTable(e.target.value)} style={{ flex: 1 }}>
                    {accessTables.map((t) => <option key={t.name} value={t.name}>{t.name}</option>)}
                  </select>
                )}
              </div>
            </div>
            <button className="btn btn-primary" disabled={busy || !accessPath.trim() || !accessTable || !models.length} onClick={evaluateAccess}>
              Fetch MS Access Table &amp; Evaluate Tolerances
            </button>
          </div>
        )}

        {sourceTab === 'sim' && (
          <div>
            <p style={{ marginTop: 0, fontSize: 12.5, color: 'var(--text-muted)' }}>
              Test your tolerance thresholds and alarm pipeline immediately by streaming realistic operational readings derived from your dataset with configurable process-fault excursions.
            </p>
            <div className="grid-4" style={{ marginBottom: 10 }}>
              <label className="field">Batch Size (Rows)
                <input type="number" min={15} max={500} value={simRows} onChange={(e) => setSimRows(Number(e.target.value))} />
              </label>
              <label className="field">Injected Fault Rate (%)
                <input type="number" step={1} min={0} max={50} value={simFaultPct} onChange={(e) => setSimFaultPct(Number(e.target.value))} />
              </label>
              <label className="field">Sensor Noise Scale
                <input type="number" step={0.01} min={0} max={0.5} value={simNoise} onChange={(e) => setSimNoise(Number(e.target.value))} />
              </label>
              <div style={{ display: 'flex', alignItems: 'flex-end' }}>
                <button className="btn btn-primary" disabled={busy || !ws.has_dataset || !models.length} onClick={evaluateDemoBatch}>
                  {busy ? <span className="spinner" /> : null} Run Supervisory Live Batch
                </button>
              </div>
            </div>
          </div>
        )}

        {sourceTab === 'single' && (
          <div>
            <div className="grid-4" style={{ marginBottom: 10 }}>
              {singleFeatCols.map((c) => (
                <label key={c} className="field">{c}
                  <input type="text" placeholder="Enter a measurement" value={singleInputs[c] || ''} onChange={(e) => setSingleInputs((p) => ({ ...p, [c]: e.target.value }))} />
                </label>
              ))}
              <label className="field">Measured Actual ({selectedModel?.target || 'Outcome'})
                <input type="text" placeholder="Optional measured value" value={singleActual} onChange={(e) => setSingleActual(e.target.value)} />
              </label>
            </div>
            <button className="btn btn-primary" disabled={busy || !models.length} onClick={evaluateSingle}>
              Evaluate Single Live Reading
            </button>
          </div>
        )}
      </div>

      {/* 4. ENGINEERING & SUPERVISORY CONTROL-ROOM DASHBOARD */}
      {evalRes && (
        <>
          {/* Live System Alarm Banner */}
          <div className={`supervisory-banner ${statusKey}`}>
            <div className="row" style={{ gap: 12 }}>
              <span className={`alarm-pulse ${statusKey}`} />
              <div>
                <div style={{ fontWeight: 800, fontSize: 15, display: 'flex', alignItems: 'center', gap: 8 }}>
                  {statusKey === 'critical' && <ShieldAlert size={18} color="#ef4444" />}
                  {statusKey === 'warning' && <AlertTriangle size={18} color="#f59e0b" />}
                  {statusKey === 'normal' && <CheckCircle2 size={18} color="#22c55e" />}
                  SYSTEM STATUS: {String(evalRes.system_status ?? 'N/A')}
                </div>
                <div style={{ fontSize: 12.2, color: 'var(--text-muted)' }}>
                  Model: <strong>{String(evalRes.kpis?.model_label ?? 'N/A')}</strong> vs Baseline: <strong>{String(evalRes.kpis?.baseline_label ?? 'N/A')}</strong> · Source: {evalRes.source} · {evalRes.timestamp_utc}
                </div>
              </div>
            </div>
            <div className="row" style={{ gap: 8 }}>
              <span className={typeof compliance === 'number' ? 'badge badge-green' : 'badge'}>Compliance: {complianceText}</span>
              {(evalRes.kpis?.unavailable_count ?? 0) > 0 && <span className="badge">Unevaluable: {evalRes.kpis?.unavailable_count}</span>}
              <span className="badge badge-red">Breaches: {String(evalRes.kpis?.breach_count ?? 0)}</span>
              <span className="badge badge-amber">Warnings: {String(evalRes.kpis?.warning_count ?? 0)}</span>
            </div>
          </div>

          {(evalRes.system_alerts?.length ?? 0) > 0 && (
            <div className="alert alert-error">
              <strong>Automated Supervisory Alerts Triggered:</strong>
              <ul style={{ margin: '6px 0 0', paddingLeft: 18 }}>
                {(evalRes.system_alerts ?? []).map((al, i) => <li key={i}>{String(al)}</li>)}
              </ul>
            </div>
          )}

          {evalRes.input_scope && (
            <p role="status">
              {evalRes.input_scope.outcome_rows.toLocaleString()} rows supplied usable observed outcomes
              {evalRes.input_scope.observed_outcome_column && ` in ${evalRes.input_scope.observed_outcome_column}`}.
              {' '}{evalRes.input_scope.rows_without_observed_inputs.toLocaleString()} rows had all fitted inputs missing and received no prediction.
            </p>
          )}

          {/* Executive Engineering KPI Grid */}
          <div className="kpi-grid">
            <div className="kpi-card"><div className="kpi-label">Rows with evaluated tolerances</div><div className="kpi-value">{String(evalRes.row_counts?.compliance_evaluable_rows ?? "Unavailable")}</div></div>
            <div className="kpi-card"><div className="kpi-label">Tolerance Compliance</div><div className="kpi-value" style={{ color: typeof compliance === 'number' ? (compliance >= 95 ? 'var(--green)' : 'var(--red)') : undefined }}>{complianceText}</div></div>
            <div className="kpi-card"><div className="kpi-label">Critical Breaches</div><div className="kpi-value">{String(evalRes.kpis?.breach_count ?? 0)}</div></div>
            <div className="kpi-card">
              <div className="kpi-label">{classification ? 'Model Accuracy' : 'Model MAE / MAPE'}</div>
              <div className="kpi-value" style={{ fontSize: 16 }}>
                {classification
                  ? (typeof evalRes.kpis?.accuracy_pct === 'number' ? `${evalRes.kpis.accuracy_pct.toFixed(1)}%` : 'Unavailable')
                  : `${evalRes.kpis?.mae?.toFixed(3) ?? 'Unavailable'} / ${typeof evalRes.kpis?.mape_pct === 'number' ? `${evalRes.kpis.mape_pct.toFixed(2)}%` : 'Unavailable'}`}
              </div>
              {typeof evalRes.kpis?.mape_eligible_rows === 'number' && (
                <small>MAPE uses {evalRes.kpis.mape_eligible_rows.toLocaleString()} rows. {(evalRes.kpis.mape_omitted_rows ?? 0).toLocaleString()} matched rows had undefined percentage error.</small>
              )}
            </div>
            <div className="kpi-card"><div className="kpi-label">{classification ? 'Baseline Accuracy' : 'Baseline MAE'}</div><div className="kpi-value" style={{ fontSize: 16 }}>{typeof evalRes.kpis?.baseline_mae === 'number' ? evalRes.kpis.baseline_mae.toFixed(3) : typeof evalRes.kpis?.baseline_accuracy_pct === 'number' ? `${evalRes.kpis.baseline_accuracy_pct.toFixed(1)}%` : 'Unavailable'}</div></div>
            <div className="kpi-card"><div className="kpi-label">Gain vs Baseline</div><div className="kpi-value" style={{ color: typeof gainVsBase === 'number' ? (gainVsBase >= 0 ? 'var(--green)' : 'var(--amber)') : undefined }}>{typeof gainVsBase === 'number' ? `${gainVsBase >= 0 ? '+' : ''}${gainVsBase.toFixed(1)}${classification ? ' pp' : '%'}` : 'Unavailable'}</div></div>
          </div>

          {/* 4B. SIGNED ROOT-CAUSE DEVIATION ATTRIBUTION (WHAT CAUSED INCREASE / DECREASE VS BASELINE & HOW TO FIX IT) */}
          {rootCause && (
            <div className="card" style={{ borderLeft: '3px solid #f59e0b' }} data-supervisory-root-cause="true">
              <div className="card-title">
                <span className="row" style={{ gap: 8 }}>
                  <Wrench size={16} style={{ color: '#f59e0b' }} />
                  Model sensitivity to input changes
                </span>
                <span
                  className={`badge ${
                    rootCause.overall_direction === 'INCREASE_ABOVE_BASELINE'
                      ? 'badge-red'
                      : rootCause.overall_direction === 'DECREASE_BELOW_BASELINE'
                        ? 'badge-accent'
                        : 'badge-green'
                  }`}
                >
                  {String(rootCause.overall_direction || 'UNAVAILABLE').replace(/_/g, ' ')}
                </span>
              </div>

              {/* Executive Diagnosis Narrative */}
              <div
                className="alert alert-info"
                style={{ marginBottom: 12, fontSize: 13, lineHeight: 1.6 }}
              >
                <strong>Model comparison {rootCause.attribution_scope && `for ${rootCause.attribution_scope}`}</strong> {rootCause.summary_narrative}
              </div>

              {bridge && (
                <p role="status">
                  {bridge.cohort_rows ?? 0} rows and {(bridge.features_attempted ?? 0) - (bridge.unavailable_features?.length ?? 0)} of {bridge.features_available ?? 0} inputs contributed sensitivity estimates.
                  {bridge.response_class != null && ` Response is the probability of ${String(bridge.response_class)}.`}
                  {' '}Unattributed model response change {signed(bridge.unattributed_change)}.
                  {!!bridge.operational_reference_columns?.length && ` Reference values came from scored operational rows for ${bridge.operational_reference_columns.join(', ')}.`}
                  {' '}Use the estimates to prioritize independent process checks.
                </p>
              )}

              {/* Signed Deviation KPIs */}
              <div className="kpi-grid" style={{ marginBottom: 14 }}>
                <div className="kpi-card">
                  <div className="kpi-label">Mean observed outcome − reference</div>
                  <div className="kpi-value" style={{ fontSize: 17, color: (rootCause.mean_actual_vs_baseline_delta ?? 0) >= 0 ? '#f87171' : '#38bdf8' }}>
                    {signed(rootCause.mean_actual_vs_baseline_delta)}
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Observed percentage shift vs reference</div>
                  <div className="kpi-value" style={{ fontSize: 17, color: (rootCause.mean_actual_vs_baseline_pct ?? 0) >= 0 ? '#f87171' : '#38bdf8' }}>
                    {rootCause.mean_actual_vs_baseline_pct != null ? `${signed(rootCause.mean_actual_vs_baseline_pct, 2)}%` : 'Unavailable'}
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Mean model response − comparison model</div>
                  <div className="kpi-value" style={{ fontSize: 17 }}>
                    {signed(rootCause.mean_champion_vs_baseline_delta)}
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Mean observed outcome − prediction</div>
                  <div className="kpi-value" style={{ fontSize: 17, color: Math.abs(rootCause.mean_unexplained_residual ?? 0) > Math.abs(rootCause.mean_champion_vs_baseline_delta ?? 0) ? '#fbbf24' : 'var(--green)' }}>
                    {signed(rootCause.mean_unexplained_residual)}
                  </div>
                </div>
              </div>

              {/* Signed Diverging Waterfall / Tornado Attribution Chart */}
              {(rootCause.all_factor_attributions?.length ?? 0) > 0 && (
                <div style={{ marginBottom: 14 }}>
                  <DivergingDriverBarSVG
                    title="Signed changes in model response"
                    subtitle={rootCause.attribution_method}
                    items={rootCause.all_factor_attributions ?? []}
                  />
                </div>
              )}

              {/* Split Tables: UPWARD (+ Increase) Drivers vs DOWNWARD (- Decrease) Drivers */}
              <div className="grid-2" style={{ gap: 12, marginBottom: 14 }}>
                <div className="card" style={{ marginBottom: 0, borderTop: '2px solid #f87171' }}>
                  <div className="card-title" style={{ color: '#f87171' }}>
                    <span className="row" style={{ gap: 6 }}>
                      <TrendingUp size={15} /> Positive model sensitivities
                    </span>
                    <span className="badge badge-red">{rootCause.increase_drivers?.length ?? 0}</span>
                  </div>
                  {(rootCause.increase_drivers?.length ?? 0) > 0 ? (
                    <SimpleTable
                      title="Positive sensitivity estimates"
                      rows={(rootCause.increase_drivers ?? []).map((d) => ({
                        Feature: d.feature,
                        'Live Mean': d.live_mean,
                        'Normal Ref': d.normal_reference,
                        'Shift (σ)': `${Number(d.z_shift ?? 0) >= 0 ? '+' : ''}${Number(d.z_shift ?? 0).toFixed(2)}σ`,
                        'Impact (+Δ)': `+${Number(d.signed_impact).toFixed(4)}`,
                        'Share %': `${d.impact_share_pct}%`,
                        'Healthy Band': d.healthy_band,
                      }))}
                      maxRows={10}
                    />
                  ) : (
                    <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>No positive sensitivities were displayed.</div>
                  )}
                </div>

                <div className="card" style={{ marginBottom: 0, borderTop: '2px solid #38bdf8' }}>
                  <div className="card-title" style={{ color: '#38bdf8' }}>
                    <span className="row" style={{ gap: 6 }}>
                      <TrendingDown size={15} /> Negative model sensitivities
                    </span>
                    <span className="badge badge-accent">{rootCause.decrease_drivers?.length ?? 0}</span>
                  </div>
                  {(rootCause.decrease_drivers?.length ?? 0) > 0 ? (
                    <SimpleTable
                      title="Negative sensitivity estimates"
                      rows={(rootCause.decrease_drivers ?? []).map((d) => ({
                        Feature: d.feature,
                        'Live Mean': d.live_mean,
                        'Normal Ref': d.normal_reference,
                        'Shift (σ)': `${Number(d.z_shift ?? 0) >= 0 ? '+' : ''}${Number(d.z_shift ?? 0).toFixed(2)}σ`,
                        'Impact (−Δ)': Number(d.signed_impact).toFixed(4),
                        'Share %': `${d.impact_share_pct}%`,
                        'Healthy Band': d.healthy_band,
                      }))}
                      maxRows={10}
                    />
                  ) : (
                    <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>No negative sensitivities were displayed.</div>
                  )}
                </div>
              </div>

              {/* Actionable Engineering Remediation Playbook */}
              {(rootCause.remediation_playbook?.length ?? 0) > 0 && (
                <div>
                  <SimpleTable
                    title="Process checks for operator review"
                    rows={(rootCause.remediation_playbook ?? []).map((row) => ({
                      Priority: row.priority, Input: row.variable, 'Model sensitivity': row.impact_on_target,
                      'Observed / Reference': row.live_vs_normal, 'Suggested check': row.corrective_action,
                    }))}
                    maxRows={10}
                  />
                </div>
              )}
            </div>
          )}

          {/* 4 Engineering Charts (All automatically Zoomable + Pop-Out!) */}
          <div className="grid-2" style={{ marginBottom: 14 }}>
            <div className="card" style={{ marginBottom: 0 }}>
              <SupervisoryTrendSVG points={evalRes.trend_series || []} title={classification ? "Rolling classification accuracy" : undefined} />
            </div>
            <div className="card" style={{ marginBottom: 0 }}>
              {evalRes.spc_unavailable_reason && <p>{evalRes.spc_unavailable_reason}</p>}
              <SPCControlSVG points={evalRes.spc_points || []} limits={evalRes.spc_limits || undefined} title={evalRes.spc_limits ? undefined : "Residuals"} />
            </div>
          </div>

          {(evalRes.error_histogram?.length ?? 0) > 0 && (
            <div className="card">
              <BarChartSVG
                title="Live Prediction Error Distribution (% Error Histogram)"
                items={(evalRes.error_histogram ?? []).map((b) => ({
                  label: String(b.label ?? b.bin ?? ''),
                  value: Number(b.count || 0),
                  color: b.breach ? '#ef4444' : '#38bdf8',
                }))}
                height={190}
              />
            </div>
          )}

          {/* Active Alarm & Root-Cause Diagnostics Ledger */}
          <div className="card">
            <div className="card-title">
              <span>Tolerance Breach Alarm Ledger ({filteredAlarms.length})</span>
              <div className="row" style={{ gap: 6 }}>
                {(['ALL', 'CRITICAL', 'WARNING'] as const).map((f) => (
                  <button key={f} className={`btn btn-sm ${alarmFilter === f ? 'btn-primary' : ''}`} onClick={() => setAlarmFilter(f)}>{f}</button>
                ))}
              </div>
            </div>
            {filteredAlarms.length > 0 ? (
              <>
                <SimpleTable title="Triggered Tolerance Alarms with Signed Baseline Root Causes & Recommended Fixes" rows={alarmDisplayRows} maxRows={100} />

                {/* Interactive Single-Alarm Record Root-Cause Inspector */}
                {inspectedAlarm && (inspectedAlarm.factor_breakdown?.length ?? 0) > 0 && (
                  <div style={{ marginTop: 14, padding: 12, borderRadius: 10, background: 'var(--bg-subtle)', border: '1px solid var(--border)' }}>
                    <div className="row" style={{ justifyContent: 'space-between', marginBottom: 10, gap: 10 }}>
                      <div>
                        <strong style={{ fontSize: 13.5, color: 'var(--accent)' }}>
                          Model sensitivity for one alarmed record
                        </strong>
                        <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                          Review how modeled input changes affect the prediction for this record.
                        </div>
                      </div>
                      <select
                        value={filteredAlarms.length ? Math.min(selectedAlarmIdx, filteredAlarms.length - 1) : 0}
                        onChange={(e) => setSelectedAlarmIdx(Number(e.target.value))}
                        style={{ minWidth: 240 }}
                      >
                        {filteredAlarms.slice(0, 40).map((a, idx: number) => (
                          <option key={`${a.row_id}-${idx}`} value={idx}>
                            Record {a.row_id} · {a.deviation_direction || a.severity} (Δ={a.delta_vs_baseline ?? 'N/A'})
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="alert alert-warn" style={{ marginBottom: 10, fontSize: 12.5 }}>
                      <strong>Suggested check for record {inspectedAlarm.row_id}:</strong> {inspectedAlarm.recommended_fix}
                    </div>
                    <DivergingDriverBarSVG
                      title={`Record ${inspectedAlarm.row_id} — Signed changes in model response`}
                      subtitle={`Actual=${inspectedAlarm.actual ?? 'N/A'} | Champion=${inspectedAlarm.predicted} | Baseline=${inspectedAlarm.baseline_predicted} | Δ vs Baseline=${inspectedAlarm.delta_vs_baseline ?? 'N/A'}`}
                      items={(inspectedAlarm.factor_breakdown ?? []).map((fb) => ({
                        feature: String(fb.feature),
                        signed_impact: Number(fb.signed_impact),
                        z_shift: fb.z_shift,
                        live_mean: fb.live_value,
                        normal_reference: fb.normal_ref,
                      }))}
                    />
                  </div>
                )}
              </>
            ) : (
              <p>No alarms shown for this severity filter.</p>
            )}
          </div>

          <div className="card">
            <div className="card-title">Scored Operational Telemetry Preview</div>
            {evalRes.row_counts ? (
              <p>
                Showing the first {Math.min(120, evalRes.row_counts.telemetry_preview_rows).toLocaleString()} rows.
                {' '}Batch contains {evalRes.row_counts.input_rows.toLocaleString()} input rows,
                {' '}{evalRes.row_counts.scored_rows.toLocaleString()} predictions,
                {' '}{evalRes.row_counts.metric_evaluable_rows.toLocaleString()} rows with evaluable outcomes and
                {' '}{evalRes.row_counts.compliance_evaluable_rows.toLocaleString()} rows with evaluable tolerances.
                {' '}Exports contain all {evalRes.row_counts.export_rows.toLocaleString()} rows.
              </p>
            ) : <p>Run a new evaluation to export the full scored batch.</p>}
            <SimpleTable title="Live Scored Operational Records" rows={(evalRes.telemetry_rows ?? []).slice(0, 120)} maxRows={120} />
          </div>
        </>
      )}

      {/* Longitudinal Supervisory Run History */}
      {history.length > 0 && (
        <div className="card">
          <div className="card-title">Longitudinal Supervisory Evaluation History ({history.length} runs)</div>
          <p style={{ fontSize: 12, color: 'var(--text-muted)' }}>Past runs are historical; their model or study scope may differ from the current evaluation.</p>
          <SimpleTable title="Supervisory Monitoring Run Ledger" rows={history} maxRows={30} />
        </div>
      )}
    </div>
  );
};

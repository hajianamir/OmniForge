import { useEffect, useId, useRef, useState, type FormEvent } from 'react';
import { apiPost, toErrorMessage } from '../api';
import type { WorkspaceState } from '../types';

const ENDPOINT = '/api/workbench/s04/cluster-regression';
const MAX_PREDICTORS = 12;
const numberText = (number: number) => String(Number(number.toPrecision(7)));
const shareText = (number: number) => `${(100 * number).toFixed(2)}%`;
type Method = 'cr1' | 'wild_cluster';
interface Design {
  outcome_column: string; predictors: string[]; cluster_column: string; coefficient_column: string; include_intercept: boolean;
}
interface Diagnostics {
  smallest_cluster_size: number; largest_cluster_size: number; largest_cluster_row_share: number;
  max_design_leverage_share: number; max_coefficient_partial_leverage: number; partial_leverage_effective_clusters: number;
}
interface Contrast {
  estimate: number; standard_error: number; null_value: number; statistic: number; p_value: number;
  confidence_interval: [number, number]; confidence_level: number; degrees_of_freedom: number;
  rows: number; clusters: number; small_cluster_warning: boolean;
}
type Report = { design: Design; diagnostics: Diagnostics; study_scope: 'active_analysis_rows' } & (
  | { method: 'cr1'; result: Contrast }
  | { method: 'wild_cluster'; seed: number | null; result: { contrast: Contrast; p_value: number; draws: number;
    extreme_draws: number; enumerated: boolean; null_bootstrap_standard_error: number } }
);
interface Plan {
  outcome: string; cluster: string; predictors: string[]; coefficient: string; includeIntercept: boolean;
  method: Method; confidence: string; nullValue: string; draws: string; seed: string;
}
const initialPlan: Plan = { outcome: '', cluster: '', predictors: [], coefficient: '', includeIntercept: true,
  method: 'cr1', confidence: '0.95', nullValue: '0', draws: '999', seed: '42' };

export function ClusterRegressionPanel({ workspace }: { workspace: WorkspaceState }) {
  const id = useId();
  const [open, setOpen] = useState(false);
  return <section className="card" aria-labelledby={`${id}-title`}>
    <h2 className="card-title" id={`${id}-title`}>Cluster-robust regression</h2>
    <p>Estimate a coefficient in a declared linear model when rows within a cluster may be dependent.</p>
    <button type="button" className="btn" aria-expanded={open} aria-controls={`${id}-content`} onClick={() => setOpen(!open)}>
      {open ? 'Close cluster regression' : 'Open cluster regression'}
    </button>
    <div id={`${id}-content`} hidden={!open}>{open && <ClusterForm workspace={workspace} />}</div>
  </section>;
}

function ClusterForm({ workspace }: { workspace: WorkspaceState }) {
  const id = useId();
  const [plan, setPlan] = useState(initialPlan);
  const [confirmed, setConfirmed] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<{ workspace: WorkspaceState; report: Report } | null>(null);
  const request = useRef<AbortController | null>(null);

  useEffect(() => {
    setConfirmed(false); setPending(false); setError(null); setSnapshot(null);
    return () => { request.current?.abort(); request.current = null; };
  }, [workspace]);

  const excluded = new Set([...workspace.excluded_columns, ...(workspace.audit_only_columns ?? []), ...(workspace.protected_engineered_columns ?? [])]);
  const columns = workspace.columns.filter((name) => !excluded.has(name));
  const numeric = workspace.numeric_columns.filter((name) => columns.includes(name));
  const candidates = numeric.filter((name) => name !== plan.outcome && name !== plan.cluster);
  const predictors = plan.predictors.filter((name) => candidates.includes(name));
  const valid = numeric.includes(plan.outcome) && columns.includes(plan.cluster) && plan.outcome !== plan.cluster
    && predictors.length === plan.predictors.length && predictors.includes(plan.coefficient);

  function change(edit: Partial<Plan>) {
    setPlan((old) => ({ ...old, ...edit })); setConfirmed(false); setSnapshot(null); setError(null);
  }

  function assignRole(role: 'outcome' | 'cluster', name: string) {
    change({ [role]: name, predictors: plan.predictors.filter((predictor) => predictor !== name),
      coefficient: plan.coefficient === name ? '' : plan.coefficient });
  }

  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!valid || !confirmed || request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setPending(true); setError(null); setSnapshot(null);
    try {
      const analysis = plan.method === 'cr1' ? { method: plan.method } : { method: plan.method, draws: Number(plan.draws), seed: Number(plan.seed) };
      const report = await apiPost<Report>(ENDPOINT, { outcome_column: plan.outcome, cluster_column: plan.cluster, predictors,
        coefficient_column: plan.coefficient, include_intercept: plan.includeIntercept, confirmed_design: true,
        null_value: Number(plan.nullValue), confidence: Number(plan.confidence), analysis }, { signal: controller.signal });
      if (!controller.signal.aborted) setSnapshot({ workspace, report });
    } catch (cause) {
      if (!controller.signal.aborted) setError(toErrorMessage(cause));
    } finally {
      if (request.current === controller) { request.current = null; setPending(false); }
    }
  }

  const select = (field: 'outcome' | 'cluster' | 'coefficient', label: string, options: string[]) => (
    <label className="field" htmlFor={`${id}-${field}`}>{label}
      <select id={`${id}-${field}`} required value={options.includes(plan[field]) ? plan[field] : ''}
        onChange={(event) => field === 'coefficient' ? change({ coefficient: event.target.value }) : assignRole(field, event.target.value)}>
        <option value="">Choose a column</option>
        {options.map((name) => <option key={name} value={name}>{name}</option>)}
      </select>
    </label>
  );
  const number = (field: 'confidence' | 'nullValue' | 'draws' | 'seed', label: string, step: 'any' | 1, min?: number, max?: number) => (
    <label className="field" htmlFor={`${id}-${field}`}>{label}
      <input id={`${id}-${field}`} type="number" step={step} min={min} max={max} required value={plan[field]}
        onChange={(event) => change({ [field]: event.target.value })} />
    </label>
  );

  if (!workspace.has_dataset) return <p>Load an active study in Studio 01 to fit a cluster regression.</p>;
  return <>
    <form aria-label="Cluster regression design" aria-busy={pending} onSubmit={run}>
      <fieldset disabled={pending}>
        <legend>Model and cluster roles</legend>
        <p>Use independent clusters and a prespecified linear model. This uses all active analysis rows, not a train/test partition.
          No automatic encoding, imputation or row removal. A coefficient describes association, not causation.</p>
        <div className="row">
          {select('outcome', 'Regression outcome', numeric.filter((name) => name !== plan.cluster))}
          {select('cluster', 'Regression cluster column', columns.filter((name) => name !== plan.outcome))}
          {select('coefficient', 'Coefficient to test', predictors)}
        </div>
        <fieldset>
          <legend>Numeric predictors ({predictors.length}/{MAX_PREDICTORS})</legend>
          <p>Choose the predictor to test and any controls. Use explicit numeric encodings for categorical terms.</p>
          <div className="row">
            {candidates.map((name, i) => <label key={name} htmlFor={`${id}-predictor-${i}`}>
              <input id={`${id}-predictor-${i}`} type="checkbox" checked={plan.predictors.includes(name)}
                disabled={!plan.predictors.includes(name) && plan.predictors.length >= MAX_PREDICTORS}
                onChange={(event) => change(event.target.checked ? { predictors: [...plan.predictors, name] }
                  : { predictors: plan.predictors.filter((value) => value !== name), coefficient: plan.coefficient === name ? '' : plan.coefficient })} />{' '}{name}
            </label>)}
          </div>
          {predictors.length !== plan.predictors.length && <button type="button" className="btn" onClick={() => change({ predictors,
            coefficient: predictors.includes(plan.coefficient) ? plan.coefficient : '' })}>Remove unavailable predictors from design</button>}
        </fieldset>
        <p><input id={`${id}-intercept`} type="checkbox" checked={plan.includeIntercept} onChange={(event) => change({ includeIntercept: event.target.checked })} />{' '}
          <label htmlFor={`${id}-intercept`}>Include intercept</label></p>
        <div className="row">
          <label className="field" htmlFor={`${id}-method`}>Cluster inference method
            <select id={`${id}-method`} value={plan.method} onChange={(event) => change({ method: event.target.value as Method })}>
              <option value="cr1">CR1 · cluster-robust OLS</option><option value="wild_cluster">Restricted wild-cluster bootstrap</option>
            </select>
          </label>
          {number('confidence', 'CR1 confidence (strictly between 0 and 1)', 'any', 0, 1)}
          {number('nullValue', 'Null coefficient value', 'any')}
          {plan.method === 'wild_cluster' && <>
            {number('draws', 'Wild bootstrap Monte Carlo draws', 1, 100, 5000)}
            {number('seed', 'Wild bootstrap seed', 1, 0, 4294967295)}
          </>}
        </div>
        {plan.method === 'wild_cluster' && <p>Applies one sign per cluster under the coefficient null. With six to ten clusters it enumerates signs;
          this removes simulation error, not the few-cluster limitation. The interval is still CR1, not a bootstrap-inverted interval.</p>}
        <p><input id={`${id}-confirm`} type="checkbox" required checked={confirmed} onChange={(event) => { setConfirmed(event.target.checked); setSnapshot(null); }} />{' '}
          <label htmlFor={`${id}-confirm`}>I confirm the fixed regression design and independence between clusters.</label></p>
        <button type="submit" className="btn btn-primary" disabled={!valid || !confirmed}>Run cluster regression</button>
      </fieldset>
      {pending && <p role="status">Running cluster regression…</p>}
      {error && <p role="alert" className="alert alert-error">{error}</p>}
    </form>
    {snapshot?.workspace === workspace && <ClusterResult report={snapshot.report} />}
  </>;
}

function ClusterResult({ report }: { report: Report }) {
  const { design, diagnostics } = report;
  const fit = report.method === 'cr1' ? report.result : report.result.contrast;
  return <section role="region" aria-label="Cluster regression result" aria-live="polite">
    <h3>Coefficient for {design.coefficient_column}</h3>
    <p>Outcome: {design.outcome_column} · Predictors: {design.predictors.join(', ')} · {design.include_intercept ? 'With intercept' : 'No intercept'}.</p>
    <p>{fit.rows} active rows in {fit.clusters} clusters ({design.cluster_column}); cluster sizes {diagnostics.smallest_cluster_size} to {diagnostics.largest_cluster_size}.</p>
    <p>Estimate: {numberText(fit.estimate)} · CR1 standard error: {numberText(fit.standard_error)} · Null: {numberText(fit.null_value)}.</p>
    <p>CR1 two-sided p-value: {numberText(fit.p_value)} · t({fit.degrees_of_freedom}) = {numberText(fit.statistic)} · {numberText(100 * fit.confidence_level)}% CR1 interval: {fit.confidence_interval.map(numberText).join(' to ')}.</p>
    {report.method === 'wild_cluster' && <p>Wild-cluster two-sided p-value: {numberText(report.result.p_value)} · {report.result.extreme_draws} extreme of {report.result.draws} sign draws
      {' · '}{report.result.enumerated ? 'Exact sign enumeration' : `Monte Carlo with plus-one correction · seed ${report.seed}`} · Null bootstrap standard deviation: {numberText(report.result.null_bootstrap_standard_error)}.</p>}
    {fit.small_cluster_warning && <p className="alert alert-info">Few clusters: fewer than 30 observed. Neither method guarantees reliable inference in small or highly uneven designs.</p>}
    <p>Largest cluster row share: {shareText(diagnostics.largest_cluster_row_share)} · Largest design leverage share: {shareText(diagnostics.max_design_leverage_share)} · Largest coefficient partial leverage: {shareText(diagnostics.max_coefficient_partial_leverage)} · Leverage-based effective cluster count: {numberText(diagnostics.partial_leverage_effective_clusters)}.</p>
    <p>Concentrated leverage means that a few clusters drive the estimate. These are diagnostics, not guarantees of coverage or independence.</p>
  </section>;
}

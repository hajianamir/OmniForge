import { useEffect, useId, useRef, useState, type FormEvent } from 'react';
import { apiGet, apiPost, toErrorMessage } from '../api';
import type { WorkspaceState } from '../types';

const PATH = '/api/workbench/s04/heldout-auc';
const format = (value: number) => String(Number(value.toPrecision(7)));
type Method = 'delong' | 'paired_swap';
type Alternative = 'two-sided' | 'greater' | 'less';
type Scope = { status: 'available'; evidence_id: string; target: string; first_model: string; second_model: string;
  positive_class: string; source: 'internal_split' | 'split_lock'; rows: number; positives: number; negatives: number };
type Availability = Scope | { status: 'unavailable'; reason: string };
type Result = { scope: Scope } & (
  | { method: 'delong'; result: { first_auc: number; second_auc: number; difference: number; p_value: number;
    confidence_interval: [number, number]; confidence_level: number; standard_error: number } }
  | { method: 'paired_swap'; seed: number | null; result: { first_score: number; second_score: number; difference: number; p_value: number;
    alternative: Alternative; exact: boolean; permutations: number; extreme_permutations: number } }
);

export function HeldoutAUCPanel({ workspace }: { workspace: WorkspaceState }) {
  const id = useId();
  const [open, setOpen] = useState(false);
  return <section className="card" aria-labelledby={`${id}-title`}>
    <h2 className="card-title" id={`${id}-title`}>Held-out model comparison · ROC AUC</h2>
    <p>Compare the native AutoML champion and a fixed L1 logistic baseline on the same reserved binary holdout.</p>
    <button type="button" className="btn" aria-expanded={open} aria-controls={`${id}-content`} onClick={() => setOpen(!open)}>
      {open ? 'Close held-out AUC comparison' : 'Open held-out AUC comparison'}
    </button>
    <div id={`${id}-content`} hidden={!open}>{open && <HeldoutAUCForm workspace={workspace} />}</div>
  </section>;
}

function HeldoutAUCForm({ workspace }: { workspace: WorkspaceState }) {
  const id = useId();
  const [refresh, setRefresh] = useState(0);
  const [snapshot, setSnapshot] = useState<{ workspace: WorkspaceState; refresh: number; scope: Availability } | null>(null);
  const [method, setMethod] = useState<Method>('delong');
  const [confidence, setConfidence] = useState('0.95');
  const [draws, setDraws] = useState('999');
  const [seed, setSeed] = useState('42');
  const [alternative, setAlternative] = useState<Alternative>('two-sided');
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const runRequest = useRef<AbortController | null>(null);
  const scope = snapshot?.workspace === workspace && snapshot.refresh === refresh ? snapshot.scope : null;

  useEffect(() => {
    const controller = new AbortController();
    setBusy(false); setError(null); setResult(null); setConfirmed(false);
    apiGet<Availability>(PATH, { signal: controller.signal }).then((current) => {
      if (!controller.signal.aborted) setSnapshot({ workspace, refresh, scope: current });
    }).catch((cause: unknown) => { if (!controller.signal.aborted) setError(toErrorMessage(cause)); });
    return () => { controller.abort(); runRequest.current?.abort(); runRequest.current = null; };
  }, [workspace, refresh]);

  function change(update: () => void) {
    update(); setConfirmed(false); setResult(null); setError(null);
  }

  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (scope?.status !== 'available' || !confirmed || runRequest.current) return;
    const controller = new AbortController();
    runRequest.current = controller;
    setBusy(true); setError(null); setResult(null);
    const analysis = method === 'delong' ? { method, confidence: Number(confidence) }
      : { method, draws: Number(draws), seed: Number(seed), alternative };
    try {
      const response = await apiPost<Result>(PATH, { evidence_id: scope.evidence_id, analysis, confirmed_design: true }, { signal: controller.signal });
      if (!controller.signal.aborted && response.scope.evidence_id === scope.evidence_id) setResult(response);
    } catch (cause) {
      if (!controller.signal.aborted) setError(toErrorMessage(cause));
    } finally {
      if (runRequest.current === controller) { runRequest.current = null; setBusy(false); }
    }
  }

  return <>
    <button type="button" className="btn" onClick={() => setRefresh((old) => old + 1)}>Refresh held-out evidence</button>
    {!scope && !error && <p role="status">Checking held-out evidence…</p>}
    {scope?.status === 'unavailable' && <p role="status">{scope.reason}</p>}
    {scope?.status === 'available' && <>
      <dl>
        <dt>First model</dt><dd>{scope.first_model}</dd>
        <dt>Second model</dt><dd>{scope.second_model}</dd>
        <dt>Held-out population</dt><dd>{scope.rows} rows from the {scope.source === 'split_lock' ? 'Split Lock test partition' : 'native internal test partition'} · {scope.positives} positives · {scope.negatives} negatives</dd>
        <dt>Outcome and positive class</dt><dd>{scope.target} · {scope.positive_class}</dd>
      </dl>
      <form aria-label="Held-out AUC analysis" aria-busy={busy} onSubmit={run}>
        <fieldset disabled={busy}>
          <legend>Compare AUC: first minus second</legend>
          <div className="row">
            <label className="field" htmlFor={`${id}-method`}>AUC comparison method
              <select id={`${id}-method`} value={method} onChange={(e) => change(() => setMethod(e.target.value as Method))}>
                <option value="delong">DeLong · correlated AUCs</option>
                <option value="paired_swap">Paired score-swap randomization</option>
              </select>
            </label>
            {method === 'delong' ? <label className="field" htmlFor={`${id}-confidence`}>Confidence (strictly between 0 and 1)
              <input id={`${id}-confidence`} type="number" required step="any" min="0" max="1" value={confidence} onChange={(e) => change(() => setConfidence(e.target.value))} />
            </label> : <>
              <label className="field" htmlFor={`${id}-alternative`}>Alternative
                <select id={`${id}-alternative`} value={alternative} onChange={(e) => change(() => setAlternative(e.target.value as Alternative))}>
                  <option value="two-sided">Either direction (two-sided)</option><option value="greater">First AUC is greater</option><option value="less">First AUC is smaller</option>
                </select>
              </label>
              <label className="field" htmlFor={`${id}-draws`}>Monte Carlo draws
                <input id={`${id}-draws`} type="number" required step="1" min="100" max="5000" value={draws} onChange={(e) => change(() => setDraws(e.target.value))} />
              </label>
              <label className="field" htmlFor={`${id}-seed`}>Monte Carlo seed
                <input id={`${id}-seed`} type="number" required step="1" min="0" max="4294967295" value={seed} onChange={(e) => change(() => setSeed(e.target.value))} />
              </label>
            </>}
          </div>
          <p>{method === 'delong'
            ? 'DeLong is an asymptotic test of equal population AUCs on independent held-out rows. Its Wald interval is not clipped.'
            : 'The swap test assumes the two scores can be exchanged within each independent row under the null. This is stronger than equal population AUCs. Ten or fewer rows use exact enumeration.'}</p>
          <p>Do not use this result to select or retune a model on this holdout. It does not measure variability across retraining runs.</p>
          <p><input id={`${id}-confirm`} type="checkbox" required checked={confirmed} onChange={(e) => { setConfirmed(e.target.checked); setResult(null); }} />{' '}
            <label htmlFor={`${id}-confirm`}>I confirm the holdout was not used to select the models or tune this analysis, and that the test assumptions are appropriate.</label></p>
          <button type="submit" className="btn btn-primary" disabled={!confirmed}>Compare held-out AUC</button>
        </fieldset>
      </form>
      {busy && <p role="status">Comparing held-out AUC…</p>}
      {result && result.scope.evidence_id === scope.evidence_id && <AUCResult result={result} />}
    </>}
    {error && <p role="alert" className="alert alert-error">{error}</p>}
  </>;
}

function AUCResult({ result }: { result: Result }) {
  const report = result.result;
  const paired = result.method === 'paired_swap';
  const first = 'first_auc' in report ? report.first_auc : report.first_score;
  const second = 'second_auc' in report ? report.second_auc : report.second_score;
  return <section role="region" aria-label={paired ? 'Paired swap AUC result' : 'DeLong AUC result'} aria-live="polite">
    <h3>{paired ? 'Paired score-swap randomization' : 'DeLong correlated AUC comparison'}</h3>
    <p>First AUC: {format(first)} · Second AUC: {format(second)} · First minus second: {format(report.difference)} · p-value: {format(report.p_value)}.</p>
    {result.method === 'delong'
      ? <p>{format(100 * result.result.confidence_level)}% confidence interval: {result.result.confidence_interval.map(format).join(' to ')}. Standard error: {format(result.result.standard_error)}.</p>
      : <p>{result.result.exact ? 'Exact enumeration' : `Monte Carlo with plus-one correction · seed ${result.seed}`} · {result.result.extreme_permutations} extreme of {result.result.permutations} swaps · alternative: {result.result.alternative}.</p>}
  </section>;
}

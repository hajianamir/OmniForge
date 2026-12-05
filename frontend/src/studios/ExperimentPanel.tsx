import { useEffect, useRef, useState, type FormEvent } from 'react';
import { apiGet, apiPost, toErrorMessage } from '../api';
import { CupedRegistrationForm, CupedReport, cupedPayload, initialCupedDraft, type CupedSnapshot } from './CupedExperiment';
import {
  initialMonitoringDraft, MonitoringRegistration, MonitoringReport, monitoringPayload,
  type MonitoringSnapshot,
} from './SequentialMonitoring';

const ROOT = '/api/workbench/s04/experiments';
const SLUG = '[a-z][a-z0-9\\-]{0,63}';
const UNIT = '[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-4[0-9a-fA-F]{3}-[89aAbB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}';

interface Allocation { arm: string; weight: number }
interface Design { experiment_id: string; allocations: Allocation[] }
interface DesignPage { experiments: Design[]; next_after: string | null }
interface Arm { arm: string; assigned: number; observed: number; successes: number | null }
interface Summary {
  design: Design;
  arms: Arm[];
  sample_ratio: {
    status: 'evaluated' | 'insufficient' | 'awaiting_cuped_horizon'; assigned: number; expected_counts: number[]; p_value: number | null;
  };
}
interface LedgerEvent { sequence: number; arm: string; kind: 'assignment' | 'outcome'; event_time: string; value: number | null }
interface BayesianSnapshot {
  first_arm: string;
  second_arm: string;
  observed: [number, number];
  result: {
    expected_lift: number;
    practical_margin: number;
    probability_first_wins: number;
    probability_second_wins: number;
    probability_within_margin: number;
    expected_regret_choose_first: number;
    expected_regret_choose_second: number;
  };
}

const percent = (p: number) => `${(100 * p).toFixed(2)}%`;
const target = (id: string) => `${ROOT}/${encodeURIComponent(id)}`;

export function ExperimentPanel() {
  const [expanded, setExpanded] = useState(false);
  return (
    <section className="card" aria-labelledby="experiment-lab-title">
      <h2 id="experiment-lab-title" className="card-title">Experiment Lab · A/B/n</h2>
      <p>Pre-register a split, assign units, and record one binary primary outcome per unit. Independent of the active dataset.</p>
      <button type="button" className="btn" aria-expanded={expanded} aria-controls={expanded ? 'experiment-lab-content' : undefined}
        onClick={() => setExpanded(!expanded)}>{expanded ? 'Close Experiment Lab' : 'Open Experiment Lab'}</button>
      {expanded && <ExperimentLab />}
    </section>
  );
}

function ExperimentLab() {
  const [designs, setDesigns] = useState<Design[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [experimentId, setExperimentId] = useState('');
  const [allocations, setAllocations] = useState<Allocation[]>([{ arm: 'control', weight: 1 }, { arm: 'variant', weight: 1 }]);
  const [cupedDraft, setCupedDraft] = useState(initialCupedDraft);
  const [cuped, setCuped] = useState<CupedSnapshot | null>(null);
  const [covariate, setCovariate] = useState('');
  const [receipt, setReceipt] = useState<string | null>(null);
  const [monitoringDraft, setMonitoringDraft] = useState(initialMonitoringDraft);
  const [monitoring, setMonitoring] = useState<MonitoringSnapshot | null>(null);
  const [selection, setSelection] = useState('');
  const [summary, setSummary] = useState<Summary | null>(null);
  const [unitRef, setUnitRef] = useState('');
  const [event, setEvent] = useState<LedgerEvent | null>(null);
  const [outcome, setOutcome] = useState('1');
  const [margin, setMargin] = useState('0');
  const [bayesian, setBayesian] = useState<BayesianSnapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pending = useRef<AbortController | null>(null);

  async function run(action: (signal: AbortSignal) => Promise<void>) {
    if (pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    setError(null);
    setBusy(true);
    try {
      await action(controller.signal);
    } catch (cause) {
      if (!controller.signal.aborted) setError(toErrorMessage(cause));
    } finally {
      if (pending.current === controller) {
        pending.current = null;
        if (!controller.signal.aborted) setBusy(false);
      }
    }
  }

  async function loadDesigns(signal: AbortSignal, after?: string) {
    const result = await apiGet<DesignPage>(after ? `${ROOT}?after=${encodeURIComponent(after)}` : ROOT, { signal });
    if (signal.aborted) return;
    setDesigns((previous) => after ? [...previous, ...result.experiments.filter((d) => !previous.some((p) => p.experiment_id === d.experiment_id))] : result.experiments);
    setCursor(result.next_after);
  }

  useEffect(() => {
    void run((signal) => loadDesigns(signal));
    return () => { pending.current?.abort(); pending.current = null; };
  }, []);

  async function load(id: string, signal: AbortSignal) {
    const [view, currentCuped] = await Promise.all([
      apiGet<Summary>(target(id), { signal }), apiGet<CupedSnapshot>(`${target(id)}/cuped`, { signal }),
    ]);
    if (!signal.aborted) { setSummary(view); setCuped(currentCuped); }
  }

  function choose(id: string) {
    setSelection(id);
    setSummary(null);
    setBayesian(null);
    setMonitoring(null);
    setEvent(null);
    setUnitRef(''); setCuped(null); setCovariate(''); setReceipt(null);
    if (id) void run((signal) => load(id, signal));
  }

  function register(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    void run(async (signal) => {
      const design = await apiPost<Design>(ROOT, {
        experiment_id: experimentId, allocations, monitoring: cupedDraft.enabled ? null : monitoringPayload(monitoringDraft),
        cuped: cupedPayload(cupedDraft),
      }, { signal });
      if (signal.aborted) return;
      setDesigns((prev) => [...prev.filter((item) => item.experiment_id !== design.experiment_id), design]
        .sort((a, b) => a.experiment_id.localeCompare(b.experiment_id)));
      setSelection(design.experiment_id);
      setSummary(null);
      setBayesian(null);
      setMonitoring(null);
      setEvent(null);
      setUnitRef(''); setCuped(null); setCovariate(''); setReceipt(null); setCupedDraft(initialCupedDraft);
      await load(design.experiment_id, signal);
    });
  }

  function unitAction(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const submitter = (e.nativeEvent as SubmitEvent).submitter;
    if (!(submitter instanceof HTMLButtonElement)) return;
    const record = submitter.value === 'outcome';
    if (submitter.value === 'covariate') {
      if (!covariate.trim()) { setError('Enter the measured covariate before recording it.'); return; }
      setReceipt(null); setEvent(null);
      void run(async (signal) => {
        const response = await apiPost<{ captured_at: string }>(`${target(selection)}/cuped/covariate`, { unit_ref: unitRef, value: Number(covariate) }, { signal });
        if (!signal.aborted) setReceipt(response.captured_at);
      });
      return;
    }
    setBayesian(null);
    setMonitoring(null);
    setEvent(null);
    void run(async (signal) => {
      const next = await apiPost<LedgerEvent>(`${target(selection)}/${record ? 'outcome' : 'assignment'}`, {
        unit_ref: unitRef, ...(record ? { value: Number(outcome) } : {}),
      }, { signal });
      if (!signal.aborted) setEvent(next);
      await load(selection, signal);
    });
  }

  const fixedCuped = cuped && cuped.status !== 'not_configured' ? cuped : null;
  const analyzable = summary?.arms.length === 2 && summary.arms.every((arm) => arm.assigned > 0 && arm.assigned === arm.observed)
    && (!fixedCuped || fixedCuped.observed === fixedCuped.target_assignments);

  return (
    <div id="experiment-lab-content" aria-busy={busy}>
      <p>Use random UUIDs, not names, emails, or customer identifiers. Experiments belong to the current Workbench identity. Anyone using the same API key shares that identity.</p>
      {error && <p role="alert" className="alert alert-error">{error}</p>}
      {busy && <p role="status">Updating experiment ledger…</p>}
      <form aria-label="Register experiment" onSubmit={register}>
        <fieldset disabled={busy}>
          <legend>Register a fixed allocation</legend>
          <label>Experiment ID <input required pattern={SLUG} maxLength={64} value={experimentId}
            onChange={(e) => setExperimentId(e.target.value)} placeholder="checkout-v1" /></label>
          {allocations.map((item, index) => (
            <div className="row" key={index}>
              <label>Arm {index + 1} <input required pattern={SLUG} maxLength={64} value={item.arm}
                onChange={(e) => setAllocations((prev) => prev.map((a, i) => i === index ? { ...a, arm: e.target.value } : a))} /></label>
              <label>Weight {index + 1} <input required type="number" min={1} max={10000} step={1} value={Number.isNaN(item.weight) ? '' : item.weight}
                onChange={(e) => setAllocations((prev) => prev.map((a, i) => i === index ? { ...a, weight: e.target.valueAsNumber } : a))} /></label>
              {index >= 2 && <button type="button" className="btn" aria-label={`Remove arm ${index + 1}`}
                onClick={() => setAllocations((prev) => prev.filter((_, i) => i !== index))}>Remove</button>}
            </div>
          ))}
          <CupedRegistrationForm draft={cupedDraft} onChange={setCupedDraft} armCount={allocations.length} />
          {!cupedDraft.enabled && <MonitoringRegistration draft={monitoringDraft} arms={allocations.map(({ arm }) => arm)} onChange={setMonitoringDraft} />}
          <div className="row">
            <button type="button" className="btn" disabled={allocations.length >= 10 || cupedDraft.enabled}
              onClick={() => setAllocations((prev) => [...prev, { arm: '', weight: 1 }])}>Add arm</button>
            <button type="submit" className="btn btn-primary">Register experiment</button>
          </div>
        </fieldset>
      </form>
      <div className="row">
        <label>Saved experiments <select value={selection} disabled={busy} onChange={(e) => choose(e.target.value)}>
          <option value="">Choose an experiment</option>
          {designs.map((design) => <option key={design.experiment_id} value={design.experiment_id}>{design.experiment_id}</option>)}
        </select></label>
        {cursor && <button type="button" className="btn" disabled={busy} onClick={() => { void run((signal) => loadDesigns(signal, cursor)); }}>Load more experiments</button>}
        {selection && <button type="button" className="btn" disabled={busy} onClick={() => {
          setBayesian(null);
          setMonitoring(null);
          setSummary(null);
          setCuped(null);
          void run((signal) => load(selection, signal));
        }}>Refresh counts</button>}
      </div>
      {summary && <>
        <h3>Experiment: {summary.design.experiment_id}</h3>
        <div className="table-wrap">
          <table aria-label="Experiment arm counts">
            <thead><tr><th scope="col">Arm</th><th scope="col">Weight</th><th scope="col">Assigned</th><th scope="col">Observed</th><th scope="col">Successes</th><th scope="col">Awaiting outcome</th></tr></thead>
            <tbody>{summary.arms.map((arm, index) => <tr key={arm.arm}>
              <th scope="row">{arm.arm}</th><td>{summary.design.allocations[index].weight}</td><td>{arm.assigned}</td>
              <td>{arm.observed}</td><td>{arm.successes ?? 'Withheld'}</td><td>{arm.assigned - arm.observed}</td>
            </tr>)}</tbody>
          </table>
        </div>
        <p>Sample ratio mismatch (fixed-horizon assignment diagnostic): {summary.sample_ratio.status === 'awaiting_cuped_horizon' ? 'withheld until the fixed CUPED horizon is complete.'
          : summary.sample_ratio.p_value == null ? 'insufficient expected assignments; each arm needs at least five.'
            : `p = ${summary.sample_ratio.p_value.toPrecision(4)}.`}</p>
        <form aria-label="Experiment unit" onSubmit={unitAction}>
          <fieldset disabled={busy}>
            <legend>Assignment and primary outcome</legend>
            <label>Unit reference (UUID v4) <input required pattern={UNIT} maxLength={36} autoComplete="off"
              value={unitRef} onChange={(e) => { setUnitRef(e.target.value); setEvent(null); setCovariate(''); setReceipt(null); }} /></label>
            {typeof globalThis.crypto?.randomUUID === 'function' && <button type="button" className="btn" onClick={() => {
              setUnitRef(globalThis.crypto.randomUUID()); setEvent(null); setCovariate(''); setReceipt(null);
            }}>Generate unit reference</button>}
            {fixedCuped && <>
              <label>Pre-assignment covariate value <input type="number" step="any" min={-1000000} max={1000000} value={covariate}
                onChange={(e) => { setCovariate(e.target.value); setReceipt(null); }} /></label>
              <button type="submit" value="covariate" className="btn">Record CUPED covariate</button>
            </>}
            <button type="submit" value="assignment" className="btn btn-primary">Assign unit</button>
            <label>Primary outcome <select value={outcome} onChange={(e) => setOutcome(e.target.value)}>
              <option value="1">Success (1)</option><option value="0">Failure (0)</option>
            </select></label>
            <button type="submit" value="outcome" className="btn">Record outcome</button>
          </fieldset>
        </form>
        {receipt && <p role="status">Covariate recorded by the server at {receipt}.</p>}
        {fixedCuped && <CupedReport snapshot={fixedCuped} />}
        {event && <p role="status">{event.kind === 'assignment' ? 'Assigned to' : `Recorded outcome ${event.value} for`} <strong>{event.arm}</strong> · event {event.sequence}</p>}
        {!fixedCuped && <button type="button" className="btn" disabled={busy} onClick={() => {
          setMonitoring(null);
          void run(async (signal) => {
            const snapshot = await apiGet<MonitoringSnapshot>(`${target(selection)}/monitoring`, { signal });
            if (!signal.aborted) setMonitoring(snapshot);
          });
        }}>Load sequential snapshot</button>}
        {monitoring && <MonitoringReport snapshot={monitoring} />}
        {summary.arms.length === 2 && <form aria-label="Bayesian A/B comparison" onSubmit={(e) => {
          e.preventDefault();
          setBayesian(null);
          void run(async (signal) => {
            const report = await apiPost<BayesianSnapshot>(`${target(selection)}/bayesian`, { practical_margin: Number(margin) }, { signal });
            if (!signal.aborted) setBayesian(report);
          });
        }}>
          <fieldset disabled={busy || !analyzable}>
            <legend>Bayesian A/B snapshot</legend>
            <label>Practical margin (0–1) <input type="number" min={0} max={1} step="any" required value={margin} onChange={(e) => {
              setMargin(e.target.value); setBayesian(null);
            }} /></label>
            <button type="submit" className="btn">{fixedCuped ? 'Compare raw arms (Bayesian)' : 'Compare arms'}</button>
          </fieldset>
          {!analyzable && <p>{fixedCuped ? 'Complete the fixed CUPED enrollment and all outcomes before comparing arms.'
            : 'Each arm needs recorded outcomes for all its assignments to compare arms.'}</p>}
          <p>Uses uniform Beta(1,1) priors and a fixed snapshot. It is not a p-value or a decision to stop the experiment.</p>
        </form>}
        {bayesian && <section aria-label="Bayesian comparison results">
          <h4>Posterior comparison · {bayesian.observed.join(' / ')} recorded outcomes</h4>
          <dl>
            <dt>{bayesian.first_arm} beats {bayesian.second_arm} by the margin</dt><dd>{percent(bayesian.result.probability_first_wins)}</dd>
            <dt>{bayesian.second_arm} beats {bayesian.first_arm} by the margin</dt><dd>{percent(bayesian.result.probability_second_wins)}</dd>
            <dt>Difference within the margin ({percent(bayesian.result.practical_margin)})</dt><dd>{percent(bayesian.result.probability_within_margin)}</dd>
            <dt>Expected lift (second minus first)</dt><dd>{percent(bayesian.result.expected_lift)}</dd>
          </dl>
        </section>}
      </>}
    </div>
  );
}

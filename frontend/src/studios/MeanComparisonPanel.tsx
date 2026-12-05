import { useEffect, useId, useRef, useState, type FormEvent } from 'react';
import { apiPost, toErrorMessage } from '../api';
import type { WorkspaceState } from '../types';

const ENDPOINT = '/api/workbench/s04/mean-comparison';
type Design = 'independent' | 'paired';
type Effect = 'cliffs_delta' | 'hedges_g';
type Bootstrap = 'bca' | 'cluster_percentile';
type Method = Effect | Bootstrap | 'equivalence' | 'non_inferiority';
const isBootstrap = (method: Method): method is Bootstrap => method === 'bca' || method === 'cluster_percentile';
type Direction = 'higher' | 'lower';

interface Contrast { difference: number; standard_error: number; degrees_of_freedom: number }
interface DisclosedSample { design: Design; study_rows: number; first_size: number; second_size: number; rows_in_other_groups: number }
type Comparison = { sample: DisclosedSample; order: 'first_minus_second' } & (
  | { method: Effect; result: { estimate: number } }
  | { method: Bootstrap; resampling_unit: 'matched_pair' | 'cluster'; seed: number; result: {
    estimate: number; lower: number; upper: number; confidence_level: number; units: number; draws: number } }
  | { method: 'equivalence'; result: { contrast: Contrast; lower_margin: number; upper_margin: number;
    alpha: number; p_lower: number; p_upper: number; p_value: number; confidence_interval: [number, number]; equivalent: boolean } }
  | { method: 'non_inferiority'; result: { contrast: Contrast; direction: Direction; tolerated_loss: number;
    null_boundary: number; alpha: number; p_value: number; confidence_bound: number; non_inferior: boolean } }
);

const NAMES = { cliffs_delta: 'Cliff’s delta', hedges_g: 'Hedges’ g', equivalence: 'Equivalence (TOST)', non_inferiority: 'Non-inferiority',
  bca: 'BCa bootstrap interval', cluster_percentile: 'Whole-cluster bootstrap interval' };
const printed = (value: number) => String(Number(value.toPrecision(7)));

export function MeanComparisonPanel({ workspace }: { workspace: WorkspaceState }) {
  const id = useId();
  const [expanded, setExpanded] = useState(false);
  return <section className="card" aria-labelledby={`${id}-title`}>
    <h2 className="card-title" id={`${id}-title`}>Effect sizes and fixed-horizon comparisons</h2>
    <p>Compare independent groups or matched rows using a design chosen before you inspect the results.</p>
    <button type="button" className="btn" aria-expanded={expanded} aria-controls={`${id}-content`} onClick={() => setExpanded((old) => !old)}>
      {expanded ? 'Close fixed-horizon comparison' : 'Open fixed-horizon comparison'}
    </button>
    <div id={`${id}-content`} hidden={!expanded}>{expanded && <ComparisonForm workspace={workspace} />}</div>
  </section>;
}

interface Draft {
  design: Design; method: Method; firstColumn: string; secondColumn: string; outcome: string; group: string;
  firstGroup: string; secondGroup: string; alpha: string; lower: string; upper: string; loss: string; direction: Direction;
  cluster: string; confidence: string; draws: string; seed: string;
}
const initialDraft: Draft = { design: 'independent', method: 'cliffs_delta', firstColumn: '', secondColumn: '', outcome: '', group: '',
  firstGroup: '', secondGroup: '', alpha: '0.05', lower: '', upper: '', loss: '', direction: 'higher',
  cluster: '', confidence: '0.95', draws: '999', seed: '42' };

function ComparisonForm({ workspace }: { workspace: WorkspaceState }) {
  const id = useId();
  const [draft, setDraft] = useState(initialDraft);
  const [confirmed, setConfirmed] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<{ workspace: WorkspaceState; result: Comparison } | null>(null);
  const request = useRef<AbortController | null>(null);

  useEffect(() => {
    setConfirmed(false);
    setError(null);
    setPending(false);
    setSnapshot(null);
    return () => { request.current?.abort(); request.current = null; };
  }, [workspace]);

  const blocked = new Set([...workspace.excluded_columns, ...(workspace.audit_only_columns ?? []), ...(workspace.protected_engineered_columns ?? [])]);
  const columns = workspace.columns.filter((column) => !blocked.has(column));
  const numeric = workspace.numeric_columns.filter((column) => columns.includes(column));
  const tests = (draft.design === 'independent' ? ['cliffs_delta', 'hedges_g', 'equivalence', 'non_inferiority']
    : ['equivalence', 'non_inferiority', 'bca', 'cluster_percentile']) as Method[];
  const change = (values: Partial<Draft>) => {
    setDraft((previous) => ({ ...previous, ...values }));
    setSnapshot(null);
    setConfirmed(false);
    setError(null);
  };

  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!confirmed || request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setPending(true);
    setSnapshot(null);
    setError(null);
    const sample = draft.design === 'paired'
      ? { design: draft.design, first_column: draft.firstColumn, second_column: draft.secondColumn }
      : { design: draft.design, outcome_column: draft.outcome, group_column: draft.group, first_group: draft.firstGroup, second_group: draft.secondGroup };
    const analysis = draft.method === 'equivalence'
      ? { method: draft.method, alpha: Number(draft.alpha), lower_margin: Number(draft.lower), upper_margin: Number(draft.upper) }
      : draft.method === 'non_inferiority'
        ? { method: draft.method, alpha: Number(draft.alpha), tolerated_loss: Number(draft.loss), direction: draft.direction }
        : isBootstrap(draft.method) ? { method: draft.method, confidence: Number(draft.confidence), draws: Number(draft.draws), seed: Number(draft.seed),
          ...(draft.method === 'cluster_percentile' ? { cluster_column: draft.cluster } : {}) }
          : { method: draft.method };
    try {
      const result = await apiPost<Comparison>(ENDPOINT, { sample, analysis, confirmed_design: confirmed }, { signal: controller.signal });
      if (!controller.signal.aborted) setSnapshot({ workspace, result });
    } catch (cause) {
      if (!controller.signal.aborted) setError(toErrorMessage(cause));
    } finally {
      if (request.current === controller) { request.current = null; setPending(false); }
    }
  }

  const column = (field: 'firstColumn' | 'secondColumn' | 'outcome' | 'group' | 'cluster', label: string, options: string[]) => (
    <label className="field" htmlFor={`${id}-${field}`}>{label}
      <select id={`${id}-${field}`} name={field} required value={options.includes(draft[field]) ? draft[field] : ''}
        onChange={(event) => change({ [field]: event.target.value })}>
        <option value="">Choose a column</option>
        {options.map((option) => <option key={option} value={option}>{option}</option>)}
      </select>
    </label>
  );
  const number = (field: 'alpha' | 'lower' | 'upper' | 'loss' | 'confidence' | 'draws' | 'seed', label: string, min?: number, max?: number, step: 'any' | 1 = 'any') => (
    <label className="field" htmlFor={`${id}-${field}`}>{label}
      <input id={`${id}-${field}`} name={field} type="number" step={step} min={min} max={max} required
        value={draft[field]} onChange={(event) => change({ [field]: event.target.value })} />
    </label>
  );
  const labelForGroup = (field: 'firstGroup' | 'secondGroup', label: string) => (
    <label className="field" htmlFor={`${id}-${field}`}>{label}
      <input id={`${id}-${field}`} name={field} type="text" autoComplete="off" spellCheck={false} required maxLength={256}
        value={draft[field]} onChange={(event) => change({ [field]: event.target.value })} />
    </label>
  );

  if (!workspace.has_dataset) return <p>Load an active study in Studio 01 to compare its measurements.</p>;
  return <>
    <form aria-label="Fixed-horizon study comparison" aria-describedby={`${id}-plan`} aria-busy={pending} onSubmit={run}>
      <p id={`${id}-plan`}>All comparisons are first minus second. Use one row per independent unit or matched pair, with a fixed study window.
        This uses active study rows, not a train/test partition; missing participating values are not silently removed.</p>
      <fieldset disabled={pending}>
        <legend>Study layout and analysis</legend>
        <div className="row">
          <label className="field" htmlFor={`${id}-design`}>Study layout
            <select id={`${id}-design`} name="design" value={draft.design} onChange={(event) => {
              const design = event.target.value as Design;
              const incompatible = design === 'paired' ? draft.method === 'cliffs_delta' || draft.method === 'hedges_g' : isBootstrap(draft.method);
              change({ design, method: incompatible ? 'equivalence' : draft.method });
            }}>
              <option value="independent">Independent groups</option><option value="paired">Matched pairs on the same row</option>
            </select>
          </label>
          <label className="field" htmlFor={`${id}-method`}>Comparison method
            <select id={`${id}-method`} name="method" value={draft.method} onChange={(event) => change({ method: event.target.value as Method })}>
              {tests.map((method) => <option key={method} value={method}>{NAMES[method]}</option>)}
            </select>
          </label>
        </div>
        {draft.design === 'paired' ? <div className="row">
          {column('firstColumn', 'First measurement column', numeric)}
          {column('secondColumn', 'Second measurement column', numeric.filter((name) => name !== draft.firstColumn))}
        </div> : <>
          <div className="row">
            {column('outcome', 'Measurement column', numeric)}
            {column('group', 'Group membership column', columns.filter((name) => name !== draft.outcome))}
            {labelForGroup('firstGroup', 'First group label')}
            {labelForGroup('secondGroup', 'Second group label')}
          </div>
          <p>Enter exact labels from a text, integer, or Boolean group column. Other groups are counted but not analyzed.</p>
        </>}
        {isBootstrap(draft.method) && <fieldset>
          <legend>Resampling configuration</legend>
          <p>{draft.method === 'bca' ? 'Resample intact matched rows and omit one row at a time for the BCa adjustment. Choose this only if matched rows are independent.'
            : 'Resample all rows of each selected cluster together. Clusters must be independent; six is the minimum, not a coverage guarantee.'}</p>
          <div className="row">
            {draft.method === 'cluster_percentile' && column('cluster', 'Cluster membership column', columns.filter((name) => name !== draft.firstColumn && name !== draft.secondColumn))}
            {number('confidence', 'Confidence (strictly between 0 and 1)', 0, 1)}
            {number('draws', 'Bootstrap draws', 100, 5000, 1)}
            {number('seed', 'Bootstrap seed', 0, 4294967295, 1)}
          </div>
          <p>Both methods estimate the row-weighted mean paired difference at a fixed horizon. No automatic subsampling.</p>
        </fieldset>}
        {(draft.method === 'equivalence' || draft.method === 'non_inferiority') && <>
          <p>Specify the margins in the measurement’s units and choose alpha before seeing results. Do not tune margins or rerun the test after every new observation.</p>
          <div className="row">
            {number('alpha', 'Alpha (strictly between 0 and 0.5)', 0, 0.5)}
            {draft.method === 'equivalence' ? <>
              {number('lower', 'Lower equivalence margin')}{number('upper', 'Upper equivalence margin')}
            </> : <>
              {number('loss', 'Tolerated loss', 0)}
              <label className="field" htmlFor={`${id}-direction`}>Preferred direction
                <select id={`${id}-direction`} name="direction" value={draft.direction} onChange={(event) => change({ direction: event.target.value as Direction })}>
                  <option value="higher">Higher is better</option><option value="lower">Lower is better</option>
                </select>
              </label>
            </>}
          </div>
        </>}
        <p><input id={`${id}-confirm`} name="confirmed-design" type="checkbox" required checked={confirmed}
          onChange={(event) => { setConfirmed(event.target.checked); setSnapshot(null); }} />{' '}
          <label htmlFor={`${id}-confirm`}>I confirm the row layout and fixed study window. I chose the analysis settings before inspecting results.</label>
        </p>
        <button type="submit" className="btn btn-primary" disabled={!confirmed}>Run fixed-horizon comparison</button>
      </fieldset>
      {pending && <p role="status">Running the comparison…</p>}
      {error && <p role="alert" className="alert alert-error">{error}</p>}
    </form>
    {snapshot?.workspace === workspace && <ComparisonReport comparison={snapshot.result} />}
  </>;
}

function ComparisonReport({ comparison }: { comparison: Comparison }) {
  const id = useId();
  const { method, sample } = comparison;
  return <section aria-labelledby={id}>
    <h3 id={id}>{NAMES[method]} result</h3>
    <p>{sample.design === 'paired' ? `${sample.first_size} matched pairs` : `First group: ${sample.first_size}; second group: ${sample.second_size}`}.
      {' '}Active study rows: {sample.study_rows}. Other-group rows not analyzed: {sample.rows_in_other_groups}.</p>
    {(method === 'cliffs_delta' || method === 'hedges_g') ? <>
      <p>Effect size (first minus second): <strong>{printed(comparison.result.estimate)}</strong>.</p>
      <p>{method === 'cliffs_delta' ? 'Cross-pair probability of first being greater minus first being smaller; ties contribute zero.'
        : 'Pooled within-group standard deviation with the exact small-sample correction.'} No p-value is computed for this effect-size estimate.</p>
    </> : method === 'equivalence' ? <>
      <p role="status"><strong>{comparison.result.equivalent ? 'Equivalence established at the specified margins' : 'Equivalence not established'}</strong></p>
      <p>Mean difference: {printed(comparison.result.contrast.difference)}; TOST p-value: {printed(comparison.result.p_value)}; alpha: {comparison.result.alpha}.</p>
      <p>Margins: {comparison.result.lower_margin} to {comparison.result.upper_margin}; {(100 * (1 - 2 * comparison.result.alpha)).toPrecision(7)}% confidence interval: {comparison.result.confidence_interval.map(printed).join(' to ')}.</p>
      <p>A failure to establish equivalence is not proof of a meaningful difference.</p>
    </> : method === 'non_inferiority' ? <>
      <p role="status"><strong>{comparison.result.non_inferior ? 'Non-inferiority established at the specified margin' : 'Non-inferiority not established'}</strong></p>
      <p>Mean difference: {printed(comparison.result.contrast.difference)}; one-sided p-value: {printed(comparison.result.p_value)}; alpha: {comparison.result.alpha}.</p>
      <p>Tolerated loss: {comparison.result.tolerated_loss}; null boundary: {comparison.result.null_boundary}; one-sided {comparison.result.direction === 'higher' ? 'lower' : 'upper'} confidence bound: {printed(comparison.result.confidence_bound)}.</p>
      <p>Non-inferiority is not a claim of equivalence or superiority.</p>
    </> : 'resampling_unit' in comparison && <>
      <p>Mean paired difference: {printed(comparison.result.estimate)}; {printed(100 * comparison.result.confidence_level)}% confidence interval: {printed(comparison.result.lower)} to {printed(comparison.result.upper)} (rounded).</p>
      <p>Resampled {comparison.result.units} {comparison.resampling_unit === 'cluster' ? 'whole clusters' : 'matched pairs'} · {comparison.result.draws} draws · seed {comparison.seed}.</p>
      <p>{comparison.resampling_unit === 'cluster' ? 'Percentile interval; larger clusters contribute more rows to the mean.' : 'Bias-corrected and accelerated interval; the jackknife omits an intact matched row.'} No p-value or equivalence decision is computed.</p>
    </>}

  </section>;
}

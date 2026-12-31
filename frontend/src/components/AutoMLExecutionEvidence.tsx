import { useEffect, useMemo, useState } from 'react';
import type { AutoMLResponse } from '../studioTypes';

function record(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown> : {};
}

function text(value: unknown): string {
  return typeof value === 'string' && value.length > 0 ? value : 'Not recorded';
}

function seconds(value: unknown): string {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
    ? `${value.toFixed(3)} s` : 'Not recorded';
}

interface ExecutionRow {
  candidate: string;
  requested: string;
  framework: string;
  estimator: string;
  fallback: string;
}

function executionRows(candidate: string, value: unknown, depth = 0): ExecutionRow[] {
  const info = record(value);
  const rows = [{ candidate, requested: text(info.requested_algorithm), framework: text(info.framework),
    estimator: text(info.estimator_class), fallback: info.used_fallback === true
      ? `Yes: ${text(info.fallback_reason)}` : info.used_fallback === false ? 'No' : 'Not recorded' }];
  if (Array.isArray(info.members) && depth < 8) {
    info.members.forEach((member, index) => rows.push(...executionRows(`${candidate} / member ${index + 1}`, member, depth + 1)));
  }
  return rows;
}

/** Reads optional evidence defensively so archived pre-contract results still render. */
export function AutoMLExecutionEvidence({ result }: { result: AutoMLResponse }) {
  const evaluation = record(result.metadata?.evaluation);
  const budget = record(evaluation.time_budget);
  const timing = record(evaluation.timing);
  const champion = record(evaluation.champion_execution);
  const rows = executionRows(`Selected: ${result.best_model_name ?? 'unknown'}`, champion);
  for (const row of result.leaderboard ?? []) {
    rows.push(...executionRows(`Candidate: ${text(row.model ?? row.model_name)}`, row.execution));
  }
  const payload = useMemo(() => {
    const evidence = record(result.metadata?.evaluation);
    return JSON.stringify({
      schema_version: 1, type: 'automl_execution_report',
      scope: 'Execution observations from this saved AutoML result; not a signed model artifact.',
      target: result.target ?? null, backend: result.backend_used ?? null,
      backend_fallback_reason: result.fallback_reason ?? null,
      selected_candidate: result.best_model_name ?? null,
      primary_metric: result.primary_metric ?? null, score: result.best_score ?? null,
      score_partition: evidence.best_score_partition ?? null,
      leaderboard_partition: evidence.leaderboard_partition ?? null,
      n_test: evidence.n_test ?? null,
      time_budget: evidence.time_budget ?? null, timing: evidence.timing ?? null,
      champion_execution: evidence.champion_execution ?? null,
      candidates: (result.leaderboard ?? []).map(row => ({
        candidate: row.model ?? row.model_name ?? null,
        execution: row.execution ?? null,
      })),
    }, null, 2);
  }, [result]);
  const [downloadUrl, setDownloadUrl] = useState<string>();
  useEffect(() => {
    const url = URL.createObjectURL(new Blob([payload], { type: 'application/json' }));
    setDownloadUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [payload]);

  return <section aria-label="AutoML execution evidence">
    <h3>What actually ran</h3>
    {Object.keys(champion).length === 0 && <p>Execution evidence was not recorded for this run. Run AutoML again to capture it.</p>}
    {champion.used_fallback === true && <p className="alert alert-warn">Selected model fallback: {text(champion.fallback_reason)}</p>}
    {budget.mode === 'soft_scheduling' ? <p>
      Soft scheduling budget: {seconds(budget.seconds)}. Running fits are not interrupted;
      final refitting, holdout evaluation and reporting can extend runtime.
      {' '}Scheduling overrun: {seconds(budget.scheduling_overrun_seconds)}.
    </p> : <p>Scheduling budget semantics were not recorded for this run.</p>}
    <div tabIndex={0} role="region" aria-label="Executed estimator identities" style={{ overflow: 'auto', maxInlineSize: '100%', maxBlockSize: '24rem' }}>
      <table className="data-table" style={{ whiteSpace: 'nowrap' }}>
        <caption>Executed estimator identities</caption>
        <thead style={{ position: 'sticky', top: 0, background: 'var(--bg)', zIndex: 1 }}><tr>
          {['Candidate', 'Requested algorithm', 'Executed framework', 'Estimator class', 'Fallback'].map(label => <th scope="col" key={label}>{label}</th>)}
        </tr></thead>
        <tbody>{rows.map((row, index) => <tr key={index}>
          <th scope="row">{row.candidate}</th><td>{row.requested}</td><td>{row.framework}</td><td>{row.estimator}</td><td>{row.fallback}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <table className="data-table">
      <caption>Native AutoML phase timings</caption>
      <thead><tr><th scope="col">Phase</th><th scope="col">Elapsed time</th></tr></thead>
      <tbody>{[
        ['Preparation', 'preparation_seconds'], ['Search', 'search_seconds'],
        ['Champion refit', 'champion_refit_seconds'], ['Holdout evaluation', 'holdout_evaluation_seconds'],
        ['Reporting', 'reporting_seconds'], ['Native total', 'total_seconds'],
      ].map(([label, key]) => <tr key={key}><th scope="row">{label}</th><td>{seconds(timing[key])}</td></tr>)}</tbody>
    </table>
    <p>Native timings exclude enclosing HTTP preprocessing and response publication.</p>
    {downloadUrl && <a className="btn" href={downloadUrl} download="omniforge-automl-execution.json">Download execution evidence (JSON)</a>}
  </section>;
}

import { useId } from 'react';

export type MonitoringMethod = 'off' | 'confidence_sequence' | 'sprt';
export interface MonitoringDraft {
  method: MonitoringMethod;
  arm: string;
  alpha: string;
  maxTrials: string;
  beta: string;
  nullProbability: string;
  alternativeProbability: string;
}

export const initialMonitoringDraft: MonitoringDraft = {
  method: 'off', arm: '', alpha: '0.05', maxTrials: '1000', beta: '0.2',
  nullProbability: '0.1', alternativeProbability: '0.15',
};

export function monitoringPayload(draft: MonitoringDraft) {
  if (draft.method === 'off') return undefined;
  return {
    method: draft.method, arm: draft.arm, alpha: Number(draft.alpha), max_trials: Number(draft.maxTrials),
    ...(draft.method === 'sprt' ? {
      beta: Number(draft.beta), null_probability: Number(draft.nullProbability),
      alternative_probability: Number(draft.alternativeProbability),
    } : {}),
  };
}

interface Prefix {
  arm: string;
  max_trials: number;
  prefix_trials: number;
  prefix_state: 'accepting' | 'blocked_by_missing_outcome' | 'trial_limit_reached';
}

export type MonitoringSnapshot = { method: 'not_configured' }
  | (Prefix & { method: 'confidence_sequence'; alpha: number; result: {
    trials: number; successes: number; lower: number; upper: number; confidence_level: number;
  } })
  | (Prefix & { method: 'sprt'; result: {
    trials: number; successes: number; status: 'continue' | 'reject_null' | 'reject_alternative';
    log_likelihood_ratio: number; lower_boundary: number; upper_boundary: number;
    null_probability: number; alternative_probability: number; alpha: number; beta: number;
  } });

interface RegistrationProps {
  draft: MonitoringDraft;
  arms: readonly string[];
  onChange: (draft: MonitoringDraft) => void;
}

export function MonitoringRegistration({ draft, arms, onChange }: RegistrationProps) {
  const id = useId();
  const available = [...new Set(arms.filter(Boolean))];
  const update = <K extends keyof MonitoringDraft>(key: K, value: MonitoringDraft[K]) => onChange({ ...draft, [key]: value });
  const number = (key: Exclude<keyof MonitoringDraft, 'method' | 'arm'>, label: string, min: number, max: number, step: number | 'any') => (
    <div><label htmlFor={`${id}-${key}`}>{label}</label>{' '}
      <input id={`${id}-${key}`} name={key} required type="number" min={min} max={max} step={step}
        value={draft[key]} onChange={(event) => update(key, event.target.value)} />
    </div>
  );
  return (
    <fieldset aria-describedby={`${id}-monitor-help`}>
      <legend>Sequential monitoring (optional)</legend>
      <p id={`${id}-monitor-help`}>Fix one method and one arm before enrolling any units. This monitors a single rate, not the difference between arms.</p>
      {([
        ['off', 'No sequential monitoring'],
        ['confidence_sequence', 'Anytime-valid confidence sequence'],
        ['sprt', 'Sequential probability ratio test (SPRT)'],
      ] as const).map(([method, label]) => (
        <div key={method}>
          <input type="radio" name="monitoring-method" id={`${id}-${method}`} checked={draft.method === method}
            onChange={() => update('method', method)} />{' '}
          <label htmlFor={`${id}-${method}`}>{label}</label>
        </div>
      ))}
      {draft.method !== 'off' && <>
        <div><label htmlFor={`${id}-arm`}>Monitored arm</label>{' '}
          <select id={`${id}-arm`} name="monitoring-arm" required value={available.includes(draft.arm) ? draft.arm : ''}
            onChange={(event) => update('arm', event.target.value)}>
            <option value="">Choose an arm</option>
            {available.map((arm) => <option key={arm} value={arm}>{arm}</option>)}
          </select>
        </div>
        {number('maxTrials', 'Maximum monitored trials', 1, 100000, 1)}
        {number('alpha', 'Alpha (0.001–0.5)', 0.001, 0.5, 'any')}
        {draft.method === 'sprt' && <>
          {number('beta', 'Beta (0.001–0.5)', 0.001, 0.5, 'any')}
          {number('nullProbability', 'Null success probability', 0.000001, 0.999999, 'any')}
          {number('alternativeProbability', 'Alternative success probability', 0.000001, 0.999999, 'any')}
        </>}
      </>}
    </fieldset>
  );
}

const percent = (p: number) => `${(100 * p).toFixed(2)}%`;
const bounds = (lower: number, upper: number) => `${percent(lower)} to ${percent(upper)}`;

export function MonitoringReport({ snapshot }: { snapshot: MonitoringSnapshot }) {
  const title = useId();
  if (snapshot.method === 'not_configured') return <p role="status">No sequential monitoring was registered for this experiment.</p>;
  const result = snapshot.result;
  const stopped = snapshot.method === 'sprt' && snapshot.result.status !== 'continue';
  return (
    <section aria-labelledby={title}>
      <h4 id={title}>Sequential monitoring · {snapshot.arm}</h4>
      <p>Requires independent binary outcomes from eligible units, with a fixed outcome definition and an unchanged success probability. Do not skip units, alter the plan, or restart the test after seeing results.</p>
      <p role="status">Assignment-order prefix: {snapshot.prefix_trials} / {snapshot.max_trials} monitored trials.</p>
      {snapshot.prefix_state === 'blocked_by_missing_outcome' && !stopped && <p>Waiting for the earliest missing outcome. Later outcomes are not used yet.</p>}
      {snapshot.prefix_state === 'trial_limit_reached' && <p>The registered monitoring limit was reached. Later assignments are outside this analysis.</p>}
      {snapshot.method === 'confidence_sequence' ? <>
        <p>{result.successes} successes in {result.trials} trials.</p>
        <p>Anytime-valid {percent(snapshot.result.confidence_level)} interval: {bounds(snapshot.result.lower, snapshot.result.upper)} (rounded).</p>
        <p>This interval covers one arm’s rate and is not an interval for a treatment effect.</p>
      </> : <>
        <p>SPRT probabilities: null {snapshot.result.null_probability}, alternative {snapshot.result.alternative_probability}; alpha {snapshot.result.alpha}, beta {snapshot.result.beta}.</p>
        <p>{snapshot.result.status === 'reject_null' ? 'Null boundary crossed' : snapshot.result.status === 'reject_alternative'
          ? 'Alternative boundary crossed' : snapshot.prefix_state === 'trial_limit_reached' ? 'Inconclusive at the registered limit' : 'No boundary crossed yet'}.
        {' '}Test used {result.trials} trials and {result.successes} successes.</p>
        {stopped && <p>Subsequent outcomes do not change the first boundary crossing.</p>}
      </>}
    </section>
  );
}

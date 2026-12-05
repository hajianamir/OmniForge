import { useId } from 'react';

const NUMBER = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
const UUID4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const MAX_HISTORY = 2000;
const fmt = (value: number) => String(Number(value.toPrecision(6)));
const pp = (value: number) => `${fmt(value * 100)} pp`;

export interface CupedDraft {
  enabled: boolean; name: string; closedAt: string; target: string; confidence: string; history: string; confirmed: boolean;
}
export const initialCupedDraft: CupedDraft = { enabled: false, name: '', closedAt: '', target: '100', confidence: '0.95', history: '', confirmed: false };

interface Contrast {
  first_arm: string; second_arm: string; first_size: number; second_size: number; first_rate: number; second_rate: number;
  raw_difference: number; adjusted_difference: number; standard_error: number; degrees_of_freedom: number;
  confidence_interval: [number, number]; p_value: number;
}
export type CupedSnapshot = { status: 'not_configured' } | {
  status: 'enrolling' | 'awaiting_outcomes' | 'insufficient_arm_size' | 'unavailable_precision' | 'evaluated';
  covariate_name: string; closed_at: string; target_assignments: number; confidence: number;
  reference_rows: number; coefficient: number; center: number; assigned: number; observed: number; result: Contrast | null;
};

export function cupedPayload(draft: CupedDraft) {
  if (!draft.enabled) return null;
  const lines = draft.history.trim().split(/\r?\n/);
  if (lines[0]?.trim() === 'unit_ref,covariate,outcome') lines.shift();
  if (lines.length < 3 || lines.length > MAX_HISTORY) throw new Error('Supply 3 to 2,000 historical pairs.');
  const seen = new Set<string>();
  const historical = lines.map((line, index) => {
    const fields = line.split(',').map((entry) => entry.trim());
    const unit_ref = fields[0]?.toLowerCase();
    const covariate = Number(fields[1]);
    if (fields.length !== 3 || !UUID4.test(unit_ref ?? '') || !NUMBER.test(fields[1] ?? '') || !Number.isFinite(covariate)
      || Math.abs(covariate) > 1_000_000 || !['0', '1'].includes(fields[2] ?? '')) {
      throw new Error(`Historical pair ${index + 1} must contain a UUID v4, a finite covariate within ±1,000,000, and binary outcome 0 or 1.`);
    }
    if (seen.has(unit_ref)) throw new Error(`Historical pair ${index + 1} repeats a unit reference.`);
    seen.add(unit_ref);
    return { unit_ref, covariate, outcome: Number(fields[2]) };
  });
  return { covariate_name: draft.name.trim(), closed_at: draft.closedAt.trim(), target_assignments: Number(draft.target),
    confidence: Number(draft.confidence), confirmed_history: draft.confirmed, historical };
}

export function CupedRegistrationForm({ draft, onChange, armCount }: { draft: CupedDraft; onChange: (next: CupedDraft) => void; armCount: number }) {
  const id = useId();
  const update = (values: Partial<CupedDraft>) => onChange({ ...draft, confirmed: false, ...values });
  return <fieldset>
    <legend>Optional fixed-horizon CUPED</legend>
    <p><input id={`${id}-enable`} type="checkbox" checked={draft.enabled} disabled={armCount !== 2} onChange={(e) => update({ enabled: e.target.checked })} />{' '}
      <label htmlFor={`${id}-enable`}>Register a CUPED adjustment</label></p>
    {armCount !== 2 && <p>CUPED is available for exactly two arms.</p>}
    {draft.enabled && <>
      <p>Use a separate historical cohort with the same covariate scale and primary outcome definition. This freezes one fit and a fixed total enrollment; sequential monitoring cannot be registered with CUPED.</p>
      <div className="row">
        <label className="field">CUPED covariate name <input required maxLength={96} value={draft.name} onChange={(e) => update({ name: e.target.value })} /></label>
        <label className="field">Historical cohort close (ISO timestamp with time zone)
          <input required placeholder="2020-09-01T12:00:00Z" maxLength={35} value={draft.closedAt} onChange={(e) => update({ closedAt: e.target.value })} /></label>
        <label className="field">Fixed total assignments <input required type="number" min={4} max={10000} step={1} value={draft.target} onChange={(e) => update({ target: e.target.value })} /></label>
        <label className="field">CUPED confidence <input required type="number" min="0.5" max="1" step="any" value={draft.confidence} onChange={(e) => update({ confidence: e.target.value })} /></label>
      </div>
      <p id={`${id}-format`}>Paste 3–2,000 rows as <code>unit_ref,covariate,outcome</code>. The header is optional. Use opaque UUID v4 references shared with your enrollment system, never names or customer IDs. The server verifies receipt order and matching references, not source timestamps or real-world identities.</p>
      <label className="field" htmlFor={`${id}-history`}>Historical CUPED pairs
        <textarea id={`${id}-history`} rows={5} required maxLength={180000} aria-describedby={`${id}-format`} value={draft.history} onChange={(e) => update({ history: e.target.value })} />
      </label>
      <p><input id={`${id}-confirm`} type="checkbox" required checked={draft.confirmed} onChange={(e) => update({ confirmed: e.target.checked })} />{' '}
        <label htmlFor={`${id}-confirm`}>I confirm this is a separate historical cohort, both measurements were recorded by its close, and experimental covariates are measured before assignment.</label></p>
    </>}
  </fieldset>;
}

export function CupedReport({ snapshot }: { snapshot: Exclude<CupedSnapshot, { status: 'not_configured' }> }) {
  const contrast = snapshot.result;
  return <section className="card" aria-label="Fixed-horizon CUPED analysis" aria-live="polite">
    <h4>Fixed-horizon CUPED · {snapshot.covariate_name}</h4>
    <p>{snapshot.assigned} of {snapshot.target_assignments} fixed assignments · {snapshot.observed} recorded outcomes.</p>
    <p>Historical cutoff (attested): {snapshot.closed_at}.</p>
    <p>Frozen fit on {snapshot.reference_rows} historical pairs · slope {fmt(snapshot.coefficient)} · reference center {fmt(snapshot.center)}.</p>
    {snapshot.status === 'enrolling' && <p>Enroll to the fixed target before comparing arms. Record each measured covariate before revealing assignment.</p>}
    {snapshot.status === 'awaiting_outcomes' && <p>Enrollment is closed. Record every outstanding outcome before CUPED inference.</p>}
    {snapshot.status === 'insufficient_arm_size' && <p>Inference is unavailable: one arm has fewer than two units. The fixed horizon cannot be extended.</p>}
    {snapshot.status === 'unavailable_precision' && <p>Inference is unavailable: the adjusted contrast has degenerate or unrepresentable variability.</p>}
    {contrast && <dl>
      <dt>Contrast</dt><dd>{contrast.first_arm} ({contrast.first_size}) minus {contrast.second_arm} ({contrast.second_size})</dd>
      <dt>Observed success rates</dt><dd>{fmt(100 * contrast.first_rate)}% vs {fmt(100 * contrast.second_rate)}%</dd>
      <dt>Raw difference</dt><dd>{pp(contrast.raw_difference)}</dd>
      <dt>CUPED adjusted difference</dt><dd>{pp(contrast.adjusted_difference)}</dd>
      <dt>{fmt(snapshot.confidence * 100)}% Welch interval</dt><dd>{pp(contrast.confidence_interval[0])} to {pp(contrast.confidence_interval[1])}</dd>
      <dt>Two-sided p-value</dt><dd>{fmt(contrast.p_value)}</dd>
    </dl>}
    <p>Conditional on the independent historical fit. The interval is not clipped; variance reduction is not guaranteed. Use independent randomized units and do not use this to stop early.</p>
  </section>;
}

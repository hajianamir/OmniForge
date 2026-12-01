import { BarChartSVG, HeatmapGrid } from './Charts';
import type { RelationshipMeasure, RelationshipResponse } from '../studioTypes';

const metricNames = {
  pearson: '|Pearson r|',
  distance_correlation: 'dCor',
  cramers_v_bias_corrected: 'Bias-corrected Cramér’s V',
  eta_squared: 'η²',
};

interface Pair extends RelationshipMeasure {
  left: string;
  right: string;
}

function relationshipTable(title: string, rows: Pair[], leftHeading: string, rightHeading: string) {
  if (!rows.length) return null;
  const value = (x: number | null | undefined) => typeof x === 'number' && Number.isFinite(x) ? x.toFixed(4) : '—';
  const columns = [leftHeading, rightHeading, 'Relationship type', 'Primary measure', 'Score', 'Pearson r', 'Spearman ρ',
    'Distance correlation', 'Bias-corrected Cramér’s V', 'η²', 'Complete pairs', 'Rows used', 'dCor rows', 'Analysis notes'];
  return (
    <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label={title}>
      <table className="data-table">
        <caption>{title}</caption>
        <thead><tr>{columns.map((column) => <th key={column} scope="col">{column}</th>)}</tr></thead>
        <tbody>{rows.map((row) => (
          <tr key={JSON.stringify([row.left, row.right])}>
            <th scope="row">{row.left}</th><td>{row.right}</td><td>{row.relationship_type}</td>
            <td>{row.association_metric ? metricNames[row.association_metric] : '—'}</td>
            <td>{value(row.association_value)}</td><td>{value(row.pearson)}</td><td>{value(row.spearman)}</td>
            <td>{value(row.dcor)}</td><td>{value(row.cramers_v)}</td><td>{value(row.eta_squared)}</td>
            <td>{row.n_complete ?? '—'}</td><td>{row.n_used ?? '—'}</td><td>{row.dcor_n ?? '—'}</td>
            <td>{[row.reason, row.dcor_reason].filter(Boolean).join(' · ') || '—'}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

function associationChart(title: string, rows: Pair[], limit: number) {
  const items = rows.flatMap((row) => {
    if (row.association_metric && typeof row.association_value === 'number' && Number.isFinite(row.association_value)) {
      return [{ label: `${row.left} × ${row.right} (${metricNames[row.association_metric]})`, value: row.association_value }];
    }
    return [];
  }).slice(0, limit);
  return items.length ? <BarChartSVG title={title} items={items} height={195} /> : null;
}

export function RelationshipResults({ result }: { result: RelationshipResponse }) {
  const scope = result.scope;
  if (!scope) {
    return <p role="status">Historical relationship results have unverified measures and row scope. Run the analysis on the updated server to calculate current associations.</p>;
  }
  const targets = (result.target_relationships ?? []).map((row) => ({ ...row, left: row.feature, right: row.target }));
  const pairs = result.pairs.map((row) => ({ ...row, left: row.feature_a, right: row.feature_b }));
  const matrix = result.correlation_matrix;
  return (
    <>
      <div className="small muted">
          <p>{scope.columns_considered.length} columns considered · {scope.pairs_returned} of {scope.pairs_considered} variable pairs shown · {scope.target_pairs_returned} of {scope.target_pairs_considered} target pairs shown.</p>
          <p>Minimum paired observations {scope.min_pair_rows} · Distance correlation sample limit {scope.distance_correlation_cap} ({scope.distance_correlation_selection}).</p>
          {scope.columns_omitted.length > 0 && <p>Columns outside the analysis scope: {scope.columns_omitted.join(', ')}</p>}
      </div>
      {!!result.unresolved_number_columns?.length && <p>Unresolved numeric formats: {result.unresolved_number_columns.join(', ')}</p>}
      {(targets.length > 0 || pairs.length > 0) && <p>Interpret association strength within each measure. Signed correlations and sample sizes appear in the tables.</p>}
      <div className="grid-2" style={{ marginBottom: 14 }}>
        {associationChart('Target association by measure', targets, 14)}
        {associationChart('Pairwise association by measure', pairs, 12)}
      </div>
      {matrix && (matrix.columns?.length ?? 0) > 1 && (
        <HeatmapGrid title="Numeric Pearson correlation matrix"
          columns={matrix.columns ?? []} values={matrix.values ?? []} pairedCounts={matrix.n_complete} />
      )}
      {!targets.length && !pairs.length && <p>No variable or target pairs are available in the active scope.</p>}
      {relationshipTable('Variable relationships with targets', targets, 'Feature', 'Target')}
      {relationshipTable('Pairwise variable relationships', pairs, 'Feature A', 'Feature B')}
    </>
  );
}

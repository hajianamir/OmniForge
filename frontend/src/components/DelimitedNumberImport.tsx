import { useId, useState, type FormEvent } from 'react';
import { apiUpload, toErrorMessage } from '../api';
import type { IngestResponse, NumberParsePreview } from '../studioTypes';

export function DelimitedNumberImport({ onLoad }: { onLoad: (response: IngestResponse) => void }) {
  const heading = useId();
  const fields = useId();
  const table = useId();
  const [options, setOptions] = useState<FormData | null>(null);
  const [preview, setPreview] = useState<NumberParsePreview | null>(null);
  const [inFlight, setInFlight] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const invalidatePreview = () => {
    setOptions(null);
    setPreview(null);
    setError(null);
  };

  const previewNumbers = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    setInFlight(true);
    invalidatePreview();
    try {
      data.set('preview_only', 'true');
      const result = await apiUpload<NumberParsePreview>('/api/workbench/s01/upload', data);
      data.delete('preview_only');
      setOptions(data);
      setPreview(result);
    } catch (err) {
      setError(toErrorMessage(err));
    } finally {
      setInFlight(false);
    }
  };

  const load = async () => {
    if (!options) return;
    setInFlight(true);
    setError(null);
    try {
      const result = await apiUpload<IngestResponse>('/api/workbench/s01/upload', options);
      invalidatePreview();
      onLoad(result);
    } catch (err) {
      setError(toErrorMessage(err));
    } finally {
      setInFlight(false);
    }
  };

  return (
    <details>
      <summary id={heading}>Import CSV or TSV with a number format</summary>
      <form aria-labelledby={heading} action="/api/workbench/s01/upload" method="post" encType="multipart/form-data" onSubmit={previewNumbers} onChange={invalidatePreview}>
        <input type="hidden" name="preview_only" value="true" />
        <fieldset disabled={inFlight}>
          <legend>Delimited file settings</legend>
          <div className="grid-2">
            <div className="field">
              <label htmlFor={`${fields}-file`}>CSV or TSV file (required)</label>
              <input id={`${fields}-file`} name="file" type="file" accept=".csv,.tsv" required />
            </div>
            <div className="field">
              <label htmlFor={`${fields}-delimiter`}>Field delimiter</label>
              <select id={`${fields}-delimiter`} name="delimiter">
                <option value="file_default">Use file extension</option>
                <option value="comma">Comma (,)</option>
                <option value="semicolon">Semicolon (;)</option>
                <option value="tab">Tab</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor={`${fields}-number-format`}>Number format (required)</label>
              <select id={`${fields}-number-format`} name="number_convention" required defaultValue="">
                <option value="" disabled>Choose a number format</option>
                <option value="dot_decimal">Decimal point, no grouping (1234.56)</option>
                <option value="dot_decimal_comma_group">Decimal point, comma grouping (1,234.56)</option>
                <option value="comma_decimal">Decimal comma, no grouping (1234,56)</option>
                <option value="comma_decimal_dot_group">Decimal comma, point grouping (1.234,56)</option>
              </select>
            </div>
          </div>
          <button type="submit" className="btn btn-primary btn-sm">Preview Number Parsing</button>
        </fieldset>
      </form>
      {error && <p role="alert" className="alert alert-error">{error}</p>}
      {inFlight && <p role="status">Reading file…</p>}
      {preview && (
        <>
          <p role="status">{preview.rows.toLocaleString()} rows and {preview.columns.toLocaleString()} columns. {preview.number_parsing.length === 0 ? 'No formatted numeric text found.' : ''}</p>
          {preview.number_parsing.length > 0 && (
            <div className="table-wrap" tabIndex={0} role="region" aria-labelledby={table}>
              <table>
                <caption id={table}>Number parse preview</caption>
                <thead>
                  <tr>
                    <th scope="col">Column</th><th scope="col">Result</th><th scope="col">Examples</th>
                  </tr>
                </thead>
                <tbody>
                  {preview.number_parsing.map((row) => (
                    <tr key={row.column}>
                      <th scope="row">{row.column}</th>
                      <td>{row.status === 'parsed' ? 'Parsed as numeric' : `${row.unresolved_count} unresolved. ${row.reason}`}</td>
                      <td>{row.samples.map(({ original, parsed }) => parsed === null ? original : `${original} → ${parsed}`).join(' · ')}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <button type="button" className="btn btn-primary btn-sm" disabled={inFlight} onClick={load}>Load Previewed File</button>
        </>
      )}
    </details>
  );
}

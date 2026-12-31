import { expect, test } from '@playwright/test';

test('Copilot discloses local execution, drafts suggestions and clears stale execution details', async ({ page }) => {
  const state = {
    session_id: 'copilot-browser', platform: { name: 'OmniForge', version: '4.0.0' },
    has_dataset: true, dataset_name: 'sample', n_rows: 3, n_cols: 2, raw_rows: 3, raw_cols: 2,
    columns: ['x', 'price'], numeric_columns: ['x', 'price'], categorical_columns: [],
    targets: ['price'], primary_target: 'price', excluded_columns: [], audit_only_columns: [],
    active_feature_cols: ['x'], active_model_name: null, active_model_metrics: {},
    split_lock: null, processing_status: {}, cached_result_keys: [],
    studio_completed: {}, workflow_checklist: [], lineage: [], theme: 'dark', project_name: 'sample',
  };
  const submitted: string[] = [];
  let fail = false;
  await page.route('**/api/workbench/**', async route => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith('/s13/chat')) {
      submitted.push(route.request().postDataJSON().message);
      if (fail) return route.fulfill({ status: 500, json: { detail: 'Request interrupted' } });
      return route.fulfill({ json: {
        reply: 'Dataset summary', history: [{ role: 'assistant', text: 'Dataset summary' }],
        provider_used: 'local_deterministic_planner', execution_mode: 'local_commands',
        tool_calls: [{ tool: 'summarize_dataset', arguments: {}, result: { n_rows: 3 } }],
        suggested_actions: ['Show correlations'],
      } });
    }
    const body = path.endsWith('/state') ? state
      : path.endsWith('/results') ? { results: {}, state }
        : path.endsWith('/s06/backends') ? { automl_backends: [] }
          : path.endsWith('/s01/catalog') ? { benchmarks: [], domains: [] }
            : path.endsWith('/s01/grid') ? { columns: [], rows: [], page: 1, total_pages: 1, total_rows: 0 } : {};
    await route.fulfill({ json: body });
  });
  await page.goto('/');
  await page.locator('[data-studio="13"]').click();
  await expect(page.getByText(/No external language model is connected/)).toBeVisible();
  const command = page.getByRole('textbox', { name: 'Copilot command' });
  await command.fill('Summarize my active dataset');
  await command.press('Enter');
  await expect(page.getByText('Last response provider: local_deterministic_planner')).toBeVisible();
  const summary = page.locator('summary').filter({ hasText: 'Tools executed in last response (1)' });
  await summary.focus();
  await summary.press('Enter');
  const details = page.getByRole('region', { name: 'Copilot tool execution details' });
  await expect(details).toContainText('summarize_dataset');
  await expect(details).toContainText('"n_rows": 3');
  await page.getByRole('button', { name: 'Show correlations', exact: true }).click();
  await expect(command).toHaveValue('Show correlations');
  expect(submitted).toEqual(['Summarize my active dataset']);
  fail = true;
  await page.getByRole('button', { name: 'Send', exact: true }).click();
  await expect(page.getByText(/Error:.*Request interrupted/)).toBeVisible();
  await expect(summary).toHaveCount(0);
  await expect(page.getByText(/Execution details are unavailable/)).toBeVisible();
  expect(submitted).toEqual(['Summarize my active dataset', 'Show correlations']);
});

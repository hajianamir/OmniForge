import { readFile } from 'node:fs/promises';
import { expect, test, type Page } from '@playwright/test';

async function openResult(page: Page, evaluation: unknown, execution: unknown = null) {
  const result = { target: 'target', backend_used: 'omniforge_native', best_model_name: 'lightgbm',
    best_score: 0.8, primary_metric: 'f1_weighted', elapsed_seconds: 51,
    leaderboard: [{ model: 'lightgbm', f1_weighted: 0.9, execution }], metadata: { evaluation } };
  const state = {
    session_id: 'execution-browser', platform: { name: 'OmniForge', version: '4.0.0' },
    has_dataset: true, dataset_name: 'example', n_rows: 100, n_cols: 2, raw_rows: 100, raw_cols: 2,
    columns: ['x', 'target'], numeric_columns: ['x', 'target'], categorical_columns: [],
    targets: ['target'], primary_target: 'target', excluded_columns: [], audit_only_columns: [],
    active_feature_cols: ['x'], active_model_name: 'lightgbm', active_model_metrics: {},
    split_lock: null, processing_status: {}, cached_result_keys: ['s06_automl'],
    studio_completed: {}, workflow_checklist: [], lineage: [], theme: 'dark', project_name: 'example',
  };
  await page.route('**/api/workbench/**', async route => {
    const path = new URL(route.request().url()).pathname;
    const body = path.endsWith('/state') ? state
      : path.endsWith('/results') ? { results: { s06_automl: result }, state }
        : path.endsWith('/s06/backends') ? { automl_backends: [] }
          : path.endsWith('/s01/catalog') ? { benchmarks: [], domains: [] }
            : path.endsWith('/s01/grid') ? { columns: [], rows: [], page: 1, total_pages: 1, total_rows: 0 } : {};
    await route.fulfill({ json: body });
  });
  await page.goto('/');
  await page.locator('[data-studio="06"]').click();
  await expect(page.getByRole('heading', { name: 'What actually ran' })).toBeVisible();
  return page.getByRole('region', { name: 'AutoML execution evidence', exact: true });
}

test('saved AutoML execution evidence shows fallback, timing and a faithful downloadable record', async ({ page }) => {
  const execution = { requested_algorithm: 'lightgbm', framework: 'scikit-learn(hgb_fallback)',
    estimator_class: 'sklearn.ensemble.HistGradientBoostingClassifier', used_fallback: true,
    fallback_reason: 'Optional lightgbm unavailable; fitted HistGradientBoostingClassifier.' };
  const evaluation = {
    best_score_partition: 'test', leaderboard_partition: 'validation', n_test: 20,
    champion_execution: { ...execution, members: [execution] },
    time_budget: { mode: 'soft_scheduling', seconds: 30, scheduling_overrun_seconds: 8 },
    timing: { preparation_seconds: 1, search_seconds: 37, champion_refit_seconds: 5,
      holdout_evaluation_seconds: 6, reporting_seconds: 2, total_seconds: 51 },
  };
  const panel = await openResult(page, evaluation, execution);
  await expect(panel.getByText(/Selected model fallback:/)).toBeVisible();
  await expect(panel.getByText(/Scheduling overrun: 8.000 s/)).toBeVisible();
  await expect(panel.getByRole('row', { name: /member 1/ })).toContainText('HistGradientBoostingClassifier');
  await expect(panel.getByRole('row', { name: /Holdout evaluation/ })).toContainText('6.000 s');
  const downloading = page.waitForEvent('download');
  await panel.getByRole('link', { name: 'Download execution evidence (JSON)' }).click();
  const download = await downloading;
  expect(download.suggestedFilename()).toBe('omniforge-automl-execution.json');
  const path = await download.path();
  expect(path).not.toBeNull();
  const exported = JSON.parse(await readFile(path!, 'utf8'));
  expect(exported.champion_execution).toEqual(evaluation.champion_execution);
  expect(exported.timing).toEqual(evaluation.timing);
  expect(exported.time_budget).toEqual(evaluation.time_budget);
  expect(exported.candidates[0].execution).toEqual(execution);
  expect(exported.score_partition).toBe('test');
  expect(exported.leaderboard_partition).toBe('validation');
  await page.setViewportSize({ width: 390, height: 844 });
  const tableRegion = panel.getByRole('region', { name: 'Executed estimator identities' });
  await tableRegion.focus();
  await expect(tableRegion).toBeFocused();
  expect(await tableRegion.evaluate(element => element.scrollWidth > element.clientWidth)).toBe(true);
});

for (const evaluation of [undefined, { champion_execution: [], timing: { search_seconds: -1 }, time_budget: null }]) {
  test(`legacy or malformed evidence remains explicitly unavailable: ${JSON.stringify(evaluation)}`, async ({ page }) => {
    const panel = await openResult(page, evaluation);
    await expect(panel.getByText(/Execution evidence was not recorded/)).toBeVisible();
    await expect(panel.getByRole('row', { name: /^Search / })).toContainText('Not recorded');
    await expect(panel.getByText(/Selected model fallback:/)).toHaveCount(0);
    await expect(panel.getByText(/Scheduling budget semantics were not recorded/)).toBeVisible();
  });
}

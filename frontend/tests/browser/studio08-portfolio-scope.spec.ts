import { expect, test } from '@playwright/test';

const apiKey = process.env.OMNIFORGE_BROWSER_API_KEY;
test.skip(!apiKey, 'Run against an isolated Workbench API with OMNIFORGE_BROWSER_API_KEY.');

test('Studio 08 requires explicit portfolio settings and displays the observation basis', async ({ page }) => {
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  await page.goto('/');
  const csv = [
    'observed_at,asset_a,asset_b,other',
    '2024-01-05,242,252,4',
    '2024-01-01,100,200,1',
    '2024-01-06,266.2,264.6,5',
    '2024-01-03,121,220.5,3',
    '2024-01-02,110,210,2',
  ].join('\n');
  await page.locator('input[accept=".csv,.tsv,.xlsx,.xls,.xlsm,.parquet,.json"]').setInputFiles({
    name: 'portfolio-scope.csv', mimeType: 'text/csv', buffer: Buffer.from(csv),
  });
  await expect(page.getByText(/Ingested 'portfolio-scope.csv'/)).toBeVisible();
  await page.locator('[data-studio="08"]').click();
  await page.getByRole('button', { name: 'Portfolio Optimization', exact: true }).click();
  const optimize = page.getByRole('button', { name: 'Run Markowitz Mean-Variance Portfolio Optimizer' });
  await expect(optimize).toBeDisabled();
  await page.getByLabel('Asset columns').selectOption(['asset_a', 'asset_b']);
  await page.getByLabel('Asset input').selectOption('prices');
  await page.getByLabel('Observation order').selectOption('time_column');
  await expect(optimize).toBeDisabled();
  await page.getByLabel('Portfolio time column').selectOption('observed_at');
  const [response] = await Promise.all([
    page.waitForResponse((entry) => entry.url().endsWith('/s08/optimize')),
    optimize.click(),
  ]);
  expect(response.ok()).toBe(true);
  expect(response.request().postDataJSON()).toMatchObject({
    asset_cols: ['asset_a', 'asset_b'], input_mode: 'prices', order: 'time_column', time_col: 'observed_at',
  });
  await expect(page.getByText(/3 of 4 return intervals used for asset_a, asset_b/)).toBeVisible();
  await expect(page.getByText(/1 off cadence/)).toBeVisible();
});

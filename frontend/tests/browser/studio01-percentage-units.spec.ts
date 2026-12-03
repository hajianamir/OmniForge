import { expect, test } from '@playwright/test';

const apiKey = process.env.OMNIFORGE_BROWSER_API_KEY;
test.skip(!apiKey, 'Requires the isolated workbench API.');

test('cleaning preview preserves mixed percentages until their bare unit is declared', async ({ page }) => {
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  await page.goto('/');
  const rows = Array.from({ length: 40 }, (_, index) => `${index % 2 ? '0.25' : '25%'},${index}`);
  await page.locator('input[accept=".csv,.tsv,.xlsx,.xls,.xlsm,.parquet,.json"]').setInputFiles({
    name: 'percentages.csv', mimeType: 'text/csv', buffer: Buffer.from(['rate,target', ...rows].join('\n')),
  });
  await expect(page.getByText(/Ingested 'percentages.csv'/)).toBeVisible();
  await page.locator('[data-studio="01"]').click();
  await page.getByRole('button', { name: 'Dry-Run Preview' }).click();
  const convention = page.getByLabel(/Percentage column rate/);
  await expect(convention).toHaveValue('');
  await convention.selectOption('percentage_points');
  const result = page.waitForResponse((response) => response.url().endsWith('/api/workbench/s01/clean'));
  await page.getByRole('button', { name: /Apply & Commit Cleaning/ }).click();
  const response = await result;
  expect(response.ok()).toBeTruthy();
  const payload = await response.json();
  expect(payload.cleaning_report.percentage_policies.rate).toBe('bare_percentage_points_to_fraction');
  await expect(page.getByText(/Cleaning \(.*\) committed/)).toBeVisible();
});

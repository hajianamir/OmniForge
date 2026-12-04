import { resolve } from 'node:path';
import { expect, test } from '@playwright/test';

const apiKey = process.env.OMNIFORGE_BROWSER_API_KEY;
test.skip(!apiKey, 'Requires the isolated Workbench API.');

test('opens a genuine legacy workbook and loads only the chosen worksheet', async ({ page }) => {
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  await page.goto('/');
  const workbook = resolve(test.info().config.rootDir, '../../../tests/fixtures/legacy_readings.xls');
  await page.locator('input[accept=".csv,.tsv,.xlsx,.xls,.xlsm,.parquet,.json"]').setInputFiles(workbook);
  await expect(page.getByText('Excel Workbook: legacy_readings.xls')).toBeVisible();
  const picker = page.getByRole('combobox').filter({ has: page.getByRole('option', { name: 'South', exact: true }) });
  await expect(picker.getByRole('option')).toHaveText(['North', 'South']);
  await picker.selectOption('South');
  const loaded = page.waitForResponse((response) =>
    response.url().endsWith('/api/workbench/s01/upload') && response.request().method() === 'POST',
  );
  await page.getByRole('button', { name: 'Load Selected Worksheet' }).click();
  const response = await loaded;
  expect(response.ok()).toBeTruthy();
  expect((await response.json()).state.n_rows).toBe(1);
  await expect(page.getByText('S-02', { exact: true })).toBeVisible();
  await expect(page.getByText('N-01', { exact: true })).toHaveCount(0);
});

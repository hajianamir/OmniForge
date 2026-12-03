import { expect, test } from '@playwright/test';

const apiKey = process.env.OMNIFORGE_BROWSER_API_KEY;
test.skip(!apiKey, 'Run against an isolated Workbench API with OMNIFORGE_BROWSER_API_KEY.');

test('Studio 08 submits its selected clock and displays the executed forecast contract', async ({ page }) => {
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  await page.goto('/');
  const lines = ['clock,observations'];
  for (let i = 39; i >= 0; i--) {
    const date = new Date(Date.UTC(2024, 11, 19 + i)).toISOString().slice(0, 10);
    lines.push(`${date},${15 + i / 3 + Math.sin(i)}`);
  }
  await page.locator('input[accept=".csv,.tsv,.xlsx,.xls,.xlsm,.parquet,.json"]').setInputFiles({
    name: 'forecast-clock.csv', mimeType: 'text/csv', buffer: Buffer.from(lines.join('\n')),
  });
  await expect(page.getByText(/Ingested 'forecast-clock.csv'/)).toBeVisible();
  await page.getByRole('button', { name: 'Split Lock', exact: true }).click();
  await page.getByRole('button', { name: 'Lock Train/Test Split' }).click();
  await expect(page.getByRole('button', { name: /Split Locked/ })).toBeVisible();
  await page.locator('[data-studio="08"]').click();

  const submit = page.getByRole('button', { name: 'Forecast Now' });
  await expect(submit).toBeDisabled();
  await page.getByRole('combobox', { name: 'Forecast order' }).selectOption('time_column');
  await page.getByRole('combobox', { name: 'Time column', exact: true }).selectOption('clock');
  await page.getByRole('spinbutton', { name: 'Horizon' }).fill('3');
  await expect(page.getByRole('status').filter({ hasText: 'Unlock Split before forecasting' })).toBeVisible();
  await expect(submit).toBeDisabled();
  await page.getByRole('button', { name: /Split Locked/ }).click();
  await page.getByRole('button', { name: 'Unlock Split', exact: true }).click();
  await expect(submit).toBeEnabled();
  const [response] = await Promise.all([
    page.waitForResponse((result) => result.url().endsWith('/s08/forecast')),
    submit.click(),
  ]);
  expect(response.ok()).toBe(true);
  expect(response.request().postDataJSON()).toMatchObject({
    target_col: 'observations', order: 'time_column', time_col: 'clock', horizon: 3,
  });
  const result = await response.json();
  await expect(page.getByText(/40 of 40 study rows ordered by clock/)).toBeVisible();
  await expect(page.getByText(new RegExp(`Executed ${result.deep_execution.executed_architecture} · Backend`))).toBeVisible();
  await expect(page.getByText(/Common post-selection evaluation across 3 of 3 windows/)).toBeVisible();
  await expect(page.getByRole('columnheader', { name: 'Paired intervals' })).toBeVisible();
});

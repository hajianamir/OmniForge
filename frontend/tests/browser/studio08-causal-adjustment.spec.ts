import { expect, test } from '@playwright/test';

const apiKey = process.env.OMNIFORGE_BROWSER_API_KEY;
test.skip(!apiKey, 'Run against an isolated Workbench API with OMNIFORGE_BROWSER_API_KEY.');

test('Studio 08 sends only the adjustment explicitly chosen in the causal form', async ({ page }) => {
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  await page.goto('/');
  const lines = ['baseline_input,treatment,outcome'];
  for (let i = 0; i < 60; i++) {
    const x = Math.sin(i);
    const t = i % 2;
    lines.push(`${x},${t},${2 * t + x}`);
  }
  await page.locator('input[accept=".csv,.tsv,.xlsx,.xls,.xlsm,.parquet,.json"]').setInputFiles({
    name: 'causal-design.csv', mimeType: 'text/csv', buffer: Buffer.from(lines.join('\n')),
  });
  await expect(page.getByText(/Ingested 'causal-design.csv'/)).toBeVisible();
  await page.locator('[data-studio="08"]').click();
  await page.getByRole('button', { name: 'Causal Inference (ATE/AIPW)' }).click();
  const form = page.getByRole('form', { name: 'Causal analysis' });
  await form.getByRole('combobox', { name: 'Treatment', exact: true }).selectOption('treatment');
  await form.getByRole('combobox', { name: 'Outcome', exact: true }).selectOption('outcome');
  expect(await form.evaluate((element: HTMLFormElement) => element.checkValidity())).toBe(false);
  const submit = form.getByRole('button', { name: 'Estimate Causal ATE' });

  await form.getByRole('radio', { name: 'No adjustment' }).check();
  const [unadjusted] = await Promise.all([
    page.waitForResponse((response) => response.url().endsWith('/s08/causal')),
    submit.click(),
  ]);
  expect(unadjusted.ok()).toBe(true);
  expect(unadjusted.request().postDataJSON().confounders).toEqual([]);
  await expect(page.getByText('Adjustment none.')).toBeVisible();

  await form.getByRole('radio', { name: 'Choose pre-treatment columns' }).check();
  await expect(form.getByRole('checkbox', { name: 'treatment' })).toHaveCount(0);
  await expect(form.getByRole('checkbox', { name: 'outcome' })).toHaveCount(0);
  await form.getByRole('checkbox', { name: 'baseline_input' }).check();
  const [adjusted] = await Promise.all([
    page.waitForResponse((response) => response.url().endsWith('/s08/causal')),
    submit.click(),
  ]);
  expect(adjusted.ok()).toBe(true);
  expect(adjusted.request().postDataJSON().confounders).toEqual(['baseline_input']);
  await expect(page.getByText('Adjustment baseline_input.')).toBeVisible();
  await expect(page.getByText(/Used 60 of 60 study rows/)).toBeVisible();
});

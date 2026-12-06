import { expect, test } from '@playwright/test';

const apiKey = process.env.OMNIFORGE_BROWSER_API_KEY;
test.skip(!apiKey, 'Run on the isolated real Workbench with OMNIFORGE_BROWSER_API_KEY.');

test('Studio 04 compares one real native holdout and clears evidence when scope changes', async ({ page }) => {
  test.setTimeout(90_000);
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  await page.goto('/');
  const rows = ['reading,load,target'];
  for (let i = 0; i < 140; i++) {
    const reading = Math.sin(i * 0.77) + i / 1000;
    const load = Math.cos(i * 0.43);
    rows.push(`${reading},${load},${reading * load + Math.sin(i * 3.33) * 0.17 > 0 ? 1 : 0}`);
  }
  await page.locator('input[accept=".csv,.tsv,.xlsx,.xls,.xlsm,.parquet,.json"]').setInputFiles({
    name: 'binary-holdout.csv', mimeType: 'text/csv', buffer: Buffer.from(rows.join('\n')),
  });
  await expect(page.getByText(/Ingested 'binary-holdout.csv'/)).toBeVisible();
  await page.locator('[data-studio="04"]').click();
  const panel = page.getByRole('region', { name: 'Held-out model comparison · ROC AUC' });
  const open = panel.getByRole('button', { name: 'Open held-out AUC comparison' });
  await open.click();
  await expect(panel.getByText(/No eligible native binary-classification holdout/)).toBeVisible();
  await page.locator('[data-studio="06"]').click();
  await page.getByLabel('Time Budget (sec)').fill('10');
  await page.getByRole('button', { name: 'Launch AutoML Tournament' }).click();
  await expect(page.getByText('Test f1_weighted', { exact: true })).toBeVisible({ timeout: 55_000 });
  await page.locator('[data-studio="04"]').click();
  await expect(panel.getByRole('button', { name: 'Close held-out AUC comparison' })).toBeVisible();
  await expect(panel.getByText('Baseline_L1LogisticRegression', { exact: true })).toBeVisible();
  await expect(panel.getByText(/28 rows from the native internal test partition/)).toBeVisible();
  const form = panel.getByRole('form', { name: 'Held-out AUC analysis' });
  const run = form.getByRole('button', { name: 'Compare held-out AUC' });
  const method = form.getByRole('combobox', { name: 'AUC comparison method', exact: true });
  const confirm = form.getByRole('checkbox', { name: /I confirm the holdout/ });
  await expect(run).toBeDisabled();
  await confirm.check();
  await run.click();
  const delong = panel.getByRole('region', { name: 'DeLong AUC result' });
  await expect(delong.getByText(/95% confidence interval/)).toBeVisible();
  await method.selectOption('paired_swap');
  await expect(delong).toHaveCount(0);
  await expect(confirm).not.toBeChecked();
  await form.getByRole('spinbutton', { name: 'Monte Carlo seed' }).fill('27');
  await confirm.check();
  await run.click();
  const swap = panel.getByRole('region', { name: 'Paired swap AUC result' });
  await expect(swap.getByText(/plus-one correction · seed 27 · \d+ extreme of 999 swaps/)).toBeVisible();
  await page.getByRole('button', { name: 'Exclusions (0)' }).click();
  await page.locator('.modal-panel').getByRole('button', { name: 'reading', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Exclusions (1)' })).toBeVisible();
  await page.locator('.modal-backdrop').click({ position: { x: 5, y: 5 } });
  await expect(swap).toHaveCount(0);
  await expect(panel.getByText(/No eligible native binary-classification holdout/)).toBeVisible();
});

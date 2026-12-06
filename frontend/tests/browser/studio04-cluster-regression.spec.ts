import { expect, test } from '@playwright/test';

const apiKey = process.env.OMNIFORGE_BROWSER_API_KEY;
test.skip(!apiKey, 'Run on the isolated Workbench with OMNIFORGE_BROWSER_API_KEY.');

test('Studio 04 reports CR1 and wild-cluster results separately and clears a stale design', async ({ page }) => {
  const rows = ['outcome,control,exposure,site'];
  let i = 0;
  for (let group = 0; group < 7; group++) {
    for (let j = 0; j < 3 + group % 6; j++, i++) {
      const x = Math.sin(i * 0.71) + group * 0.13;
      const z = Math.cos(i * 0.43);
      const y = 0.7 + 0.62 * x - 0.29 * z + Math.cos(group * 1.27) + Math.sin(i * 1.31) * 0.21;
      rows.push(`${y},${z},${x},site-${7 - group}`);
    }
  }
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  await page.goto('/');
  await page.locator('input[accept=".csv,.tsv,.xlsx,.xls,.xlsm,.parquet,.json"]').setInputFiles({
    name: 'cluster-study.csv', mimeType: 'text/csv', buffer: Buffer.from(rows.join('\n')),
  });
  await expect(page.getByText(/Ingested 'cluster-study.csv'/)).toBeVisible();
  await page.locator('[data-studio="04"]').click();
  const panel = page.getByRole('region', { name: 'Cluster-robust regression', exact: true });
  await panel.getByRole('button', { name: 'Open cluster regression' }).click();
  const form = panel.getByRole('form', { name: 'Cluster regression design' });
  const run = form.getByRole('button', { name: 'Run cluster regression' });
  const confirm = form.getByRole('checkbox', { name: /I confirm the fixed regression/ });
  await expect(run).toBeDisabled();
  await form.getByRole('combobox', { name: 'Regression outcome', exact: true }).selectOption('outcome');
  await form.getByRole('combobox', { name: 'Regression cluster column', exact: true }).selectOption('site');
  await form.getByRole('checkbox', { name: 'control', exact: true }).check();
  await form.getByRole('checkbox', { name: 'exposure', exact: true }).check();
  await form.getByRole('combobox', { name: 'Coefficient to test', exact: true }).selectOption('exposure');
  await form.getByRole('spinbutton', { name: 'Null coefficient value' }).fill('0.4');
  await confirm.check();
  await run.click();
  const result = panel.getByRole('region', { name: 'Cluster regression result' });
  await expect(result.getByText(/36 active rows in 7 clusters/)).toBeVisible();
  await expect(result.getByText(/t\(6\).*95% CR1 interval/)).toBeVisible();
  await expect(result.getByText(/Largest coefficient partial leverage/)).toBeVisible();
  await expect(result.getByText(/Wild-cluster two-sided p-value/)).toHaveCount(0);
  await form.getByRole('combobox', { name: 'Cluster inference method', exact: true }).selectOption('wild_cluster');
  await expect(result).toHaveCount(0);
  await expect(confirm).not.toBeChecked();
  await confirm.check();
  await run.click();
  await expect(result.getByText(/Wild-cluster two-sided p-value.*of 128 sign draws.*Exact sign enumeration/)).toBeVisible();
  await expect(result.getByText(/Few clusters/)).toBeVisible();
  await expect(result.getByText(/95% CR1 interval/)).toBeVisible();
  await page.getByRole('button', { name: 'Exclusions (0)' }).click();
  await page.locator('.modal-panel').getByRole('button', { name: 'control', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Exclusions (1)' })).toBeVisible();
  await page.locator('.modal-backdrop').click({ position: { x: 5, y: 5 } });
  await expect(result).toHaveCount(0);
  await expect(run).toBeDisabled();
  await expect(form.getByRole('button', { name: 'Remove unavailable predictors from design' })).toBeVisible();
});

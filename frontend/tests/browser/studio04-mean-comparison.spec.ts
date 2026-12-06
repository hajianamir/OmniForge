import { expect, test } from '@playwright/test';

const apiKey = process.env.OMNIFORGE_BROWSER_API_KEY;
test.skip(!apiKey, 'Run against an isolated Workbench API with OMNIFORGE_BROWSER_API_KEY.');

const csv = 'value,cohort,before,after\n4,A,10,11\n7,A,12,12\n9,A,15,15\n2,B,11,12\n5,B,14,14\n6,B,18,19\n10,B,22,22\n100,Other,23,23';

test('Studio 04 compares independent groups and paired rows without reusing a stale decision', async ({ page }) => {
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  await page.goto('/');
  await page.locator('input[accept=".csv,.tsv,.xlsx,.xls,.xlsm,.parquet,.json"]').setInputFiles({
    name: 'comparison-study.csv', mimeType: 'text/csv', buffer: Buffer.from(csv),
  });
  await expect(page.getByText(/Ingested 'comparison-study.csv'/)).toBeVisible();
  await page.locator('[data-studio="04"]').click();
  const panel = page.getByRole('region', { name: 'Effect sizes and fixed-horizon comparisons' });
  await panel.getByRole('button', { name: 'Open fixed-horizon comparison' }).click();
  const form = panel.getByRole('form', { name: 'Fixed-horizon study comparison' });
  const run = form.getByRole('button', { name: 'Run fixed-horizon comparison' });
  const confirm = form.getByRole('checkbox', { name: /I confirm the row layout/ });
  await expect(run).toBeDisabled();
  await form.getByRole('combobox', { name: 'Measurement column', exact: true }).selectOption('value');
  await form.getByRole('combobox', { name: 'Group membership column', exact: true }).selectOption('cohort');
  await form.getByLabel('First group label').fill('A');
  await form.getByLabel('Second group label').fill('B');
  await confirm.check();
  await run.click();
  const effect = panel.getByRole('region', { name: 'Cliff’s delta result' });
  await expect(effect.getByText(/First group: 3; second group: 4/)).toBeVisible();
  await expect(effect.getByText(/Other-group rows not analyzed: 1/)).toBeVisible();
  await expect(effect.getByText(/Effect size .*0.1666667/)).toBeVisible();
  await expect(effect.getByText(/No p-value is computed/)).toBeVisible();

  await form.getByRole('combobox', { name: 'Study layout', exact: true }).selectOption('paired');
  await expect(effect).toHaveCount(0);
  await expect(confirm).not.toBeChecked();
  await expect(form.getByRole('option', { name: 'Hedges’ g' })).toHaveCount(0);
  await form.getByRole('combobox', { name: 'First measurement column', exact: true }).selectOption('after');
  await form.getByRole('combobox', { name: 'Second measurement column', exact: true }).selectOption('before');
  await form.getByLabel('Lower equivalence margin').fill('-1');
  await form.getByLabel('Upper equivalence margin').fill('2');
  await confirm.check();
  await run.click();
  const equivalent = panel.getByRole('region', { name: 'Equivalence (TOST) result' });
  await expect(equivalent.getByText('Equivalence established at the specified margins')).toBeVisible();
  await expect(equivalent.getByText(/8 matched pairs/)).toBeVisible();

  await page.getByRole('button', { name: 'Exclusions (0)' }).click();
  await page.locator('.modal-panel').getByRole('button', { name: 'after', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Exclusions (1)' })).toBeVisible();
  await page.locator('.modal-backdrop').click({ position: { x: 5, y: 5 } });
  await expect(equivalent).toHaveCount(0);
  await expect(form.getByRole('combobox', { name: 'First measurement column', exact: true }).getByRole('option', { name: 'after', exact: true })).toHaveCount(0);
  await expect(run).toBeDisabled();
});

test('Studio 04 reports the paired and whole-cluster intervals with their resampling units', async ({ page }) => {
  const deltas = [-4, 9, 0, 2, 7, 7, -1, 3, -3, 4, 2, 12, 8, 3, 1];
  const sites = 'ZFZZFARPQAPAPPA';
  const rows = deltas.map((delta, i) => `${(i + 1) * 100 + delta},${(i + 1) * 100},${sites[i]}`);
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  await page.goto('/');
  await page.locator('input[accept=".csv,.tsv,.xlsx,.xls,.xlsm,.parquet,.json"]').setInputFiles({
    name: 'bootstrap-study.csv', mimeType: 'text/csv', buffer: Buffer.from(['after,before,site', ...rows].join('\n')),
  });
  await expect(page.getByText(/Ingested 'bootstrap-study.csv'/)).toBeVisible();
  await page.locator('[data-studio="04"]').click();
  const panel = page.getByRole('region', { name: 'Effect sizes and fixed-horizon comparisons' });
  await panel.getByRole('button', { name: 'Open fixed-horizon comparison' }).click();
  const form = panel.getByRole('form', { name: 'Fixed-horizon study comparison' });
  const run = form.getByRole('button', { name: 'Run fixed-horizon comparison' });
  const confirm = form.getByRole('checkbox', { name: /I confirm the row layout/ });
  const method = form.getByRole('combobox', { name: 'Comparison method', exact: true });
  await expect(method.getByRole('option', { name: /bootstrap interval/ })).toHaveCount(0);
  await form.getByRole('combobox', { name: 'Study layout', exact: true }).selectOption('paired');
  await form.getByRole('combobox', { name: 'First measurement column', exact: true }).selectOption('after');
  await form.getByRole('combobox', { name: 'Second measurement column', exact: true }).selectOption('before');
  await method.selectOption('bca');
  await form.getByRole('spinbutton', { name: /Confidence/ }).fill('0.9');
  await confirm.check();
  await run.click();
  const bca = panel.getByRole('region', { name: 'BCa bootstrap interval result' });
  await expect(bca.getByText(/Mean paired difference: 3\.333333; 90% confidence interval:/)).toBeVisible();
  await expect(bca.getByText(/15 matched pairs · 999 draws · seed 42/)).toBeVisible();
  await expect(bca.getByText(/jackknife omits an intact matched row/)).toBeVisible();
  await method.selectOption('cluster_percentile');
  await expect(bca).toHaveCount(0);
  await expect(confirm).not.toBeChecked();
  const clusterColumn = form.getByRole('combobox', { name: 'Cluster membership column', exact: true });
  await expect(clusterColumn.getByRole('option', { name: /before|after/ })).toHaveCount(0);
  await clusterColumn.selectOption('site');
  await form.getByRole('spinbutton', { name: 'Bootstrap seed' }).fill('27');
  await confirm.check();
  await run.click();
  const wholeCluster = panel.getByRole('region', { name: 'Whole-cluster bootstrap interval result' });
  await expect(wholeCluster.getByText(/6 whole clusters · 999 draws · seed 27/)).toBeVisible();
  await expect(wholeCluster.getByText(/larger clusters contribute more rows/)).toBeVisible();
  await page.getByRole('button', { name: 'Exclusions (0)' }).click();
  await page.locator('.modal-panel').getByRole('button', { name: 'site', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Exclusions (1)' })).toBeVisible();
  await page.locator('.modal-backdrop').click({ position: { x: 5, y: 5 } });
  await expect(wholeCluster).toHaveCount(0);
  await expect(clusterColumn.getByRole('option', { name: 'site', exact: true })).toHaveCount(0);
  await expect(run).toBeDisabled();
});

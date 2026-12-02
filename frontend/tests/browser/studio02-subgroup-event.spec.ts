import { expect, test } from '@playwright/test';

const apiKey = process.env.OMNIFORGE_BROWSER_API_KEY;
test.skip(!apiKey, 'Run against an isolated Workbench API with OMNIFORGE_BROWSER_API_KEY.');

test('Studio 02 sends the chosen event to advanced subgroup mining', async ({ page }) => {
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  await page.goto('/');
  const data = ['x,noise,target', ...Array.from({ length: 60 }, (_, i) => `${i},${i % 11},${i < 15 ? 'down' : 'up'}`)];
  await page.locator('input[accept=".csv,.tsv,.xlsx,.xls,.xlsm,.parquet,.json"]').setInputFiles({
    name: 'subgroup-events.csv', mimeType: 'text/csv', buffer: Buffer.from(data.join('\n')),
  });
  await expect(page.getByText(/Ingested 'subgroup-events.csv'/)).toBeVisible();
  await page.locator('[data-studio="02"]').click();
  await page.getByRole('button', { name: /Data Mining Lab/ }).click();
  const advanced = page.getByRole('button', { name: 'Run Advanced Mining (Beam + ARI + dCor)' });
  await advanced.click();
  await expect(page.getByText('Specify a positive category to analyze this categorical target.', { exact: true })).toBeVisible();
  await page.getByRole('textbox', { name: 'Positive category' }).fill('down');
  const [response] = await Promise.all([
    page.waitForResponse((item) => new URL(item.url()).pathname.endsWith('/s02/advanced_mining')),
    advanced.click(),
  ]);
  expect(response.ok()).toBe(true);
  expect(response.request().postDataJSON().positive_category).toBe('down');
  const result = await response.json();
  expect(result.analysis_scope.beam_search).toMatchObject({ status: 'available', positive_category: 'down' });
  expect(result.beam_subgroups[0]).toMatchObject({ subgroup_mean: 1, lift: 4 });
});

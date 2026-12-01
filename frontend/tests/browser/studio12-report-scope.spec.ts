import { expect, test } from '@playwright/test';

const apiKey = process.env.OMNIFORGE_BROWSER_API_KEY;
test.skip(!apiKey, 'Run against an isolated Workbench API with OMNIFORGE_BROWSER_API_KEY.');

test('Studio 12 honors cleared sections and the independent study appendix switch', async ({ page }) => {
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  await page.goto('/');
  const rows = ['retained_x,excluded_input,outcome'];
  for (let i = 0; i < 30; i++) rows.push(`${i},${i * 10},${30 - i}`);
  await page.locator('input[accept=".csv,.tsv,.xlsx,.xls,.xlsm,.parquet,.json"]').setInputFiles({
    name: 'report-scope.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from(rows.join('\n')),
  });
  await expect(page.getByText(/Ingested 'report-scope.csv'/)).toBeVisible();
  await page.locator('[data-studio="12"]').click();
  await expect(page.getByText(/14 \/ 14 sections selected/)).toBeVisible();

  await page.getByRole('button', { name: 'Clear', exact: true }).click();
  await page.getByLabel('Embed High-Resolution Charts & Graphs').uncheck();
  const compile = page.getByRole('button', { name: 'Compile Custom Report (0 Sections)' });
  const [appendixResponse] = await Promise.all([
    page.waitForResponse((response) => response.url().endsWith('/s12/compile')),
    compile.click(),
  ]);
  expect(appendixResponse.request().postDataJSON().selected_sections).toEqual([]);
  expect(appendixResponse.ok()).toBe(true);
  expect((await appendixResponse.json()).sections.map((item: { id: string }) => item.id)).toEqual(['dataset_appendix']);

  await page.getByLabel('Include Dataset Summary Appendix').uncheck();
  const [emptyResponse] = await Promise.all([
    page.waitForResponse((response) => response.url().endsWith('/s12/compile')),
    compile.click(),
  ]);
  expect(emptyResponse.ok()).toBe(true);
  expect(await emptyResponse.json()).toMatchObject({ sections: [], table_names: [] });
});

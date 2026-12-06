import { randomUUID } from 'node:crypto';
import { expect, test } from '@playwright/test';

const apiKey = process.env.OMNIFORGE_BROWSER_API_KEY;
test.skip(!apiKey, 'Run against an isolated Workbench API with OMNIFORGE_BROWSER_API_KEY.');

const root = '/api/workbench/s04/experiments';

test('Studio 04 registers, assigns, records and reopens a persistent experiment without a dataset', async ({ page }) => {
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  const experimentId = `browser-${randomUUID()}`;
  const path = `${root}/${experimentId}`;
  await page.goto('/');
  await page.locator('[data-studio="04"]').click();
  const panel = page.getByRole('region', { name: 'Experiment Lab · A/B/n' });
  await panel.getByRole('button', { name: 'Open Experiment Lab' }).click();
  const register = panel.getByRole('form', { name: 'Register experiment' });
  await register.getByLabel('Experiment ID').fill(experimentId);
  await register.getByRole('button', { name: 'Register experiment' }).click();
  await expect(panel.getByRole('heading', { name: `Experiment: ${experimentId}` })).toBeVisible();
  await expect(panel.getByText(/insufficient expected assignments/)).toBeVisible();
  await expect(panel.getByRole('button', { name: 'Compare arms' })).toBeDisabled();

  const unit = panel.getByRole('form', { name: 'Experiment unit' });
  const ref = randomUUID();
  await unit.getByLabel('Unit reference (UUID v4)').fill(ref);
  const [assign] = await Promise.all([
    page.waitForResponse((response) => response.url().endsWith(`${path}/assignment`)),
    unit.getByRole('button', { name: 'Assign unit' }).click(),
  ]);
  expect(assign.ok()).toBe(true);
  const arm = (await assign.json()).arm as string;
  await expect(panel.getByText(`Assigned to ${arm}`, { exact: false })).toBeVisible();
  await unit.getByRole('button', { name: 'Record outcome' }).click();
  await expect(panel.getByText(`Recorded outcome 1 for ${arm}`, { exact: false })).toBeVisible();
  const assigned = panel.getByRole('row', { name: new RegExp(`^${arm} `) });
  await expect(assigned.getByRole('cell').nth(2)).toHaveText('1');
  await expect(assigned.getByRole('cell').nth(4)).toHaveText('0');

  // Seed complete outcomes through the same authenticated, deployed API until
  // the other arm has data, then verify the actual browser comparison request.
  const headers = { 'X-API-Key': apiKey! };
  for (let i = 0; i < 40; i++) {
    const more = randomUUID();
    const next = await page.request.post(`${path}/assignment`, { headers, data: { unit_ref: more } });
    expect(next.ok()).toBe(true);
    const result = await page.request.post(`${path}/outcome`, { headers, data: { unit_ref: more, value: 0 } });
    expect(result.ok()).toBe(true);
    if ((await next.json()).arm !== arm) break;
  }
  await panel.getByRole('button', { name: 'Refresh counts' }).click();
  const compare = panel.getByRole('button', { name: 'Compare arms' });
  await expect(compare).toBeEnabled();
  await compare.click();
  await expect(panel.getByRole('region', { name: 'Bayesian comparison results' })).toBeVisible();
  await expect(panel.getByText('Expected lift (second minus first)')).toBeVisible();

  await page.reload();
  await page.locator('[data-studio="04"]').click();
  await panel.getByRole('button', { name: 'Open Experiment Lab' }).click();
  await panel.getByLabel('Saved experiments').selectOption(experimentId);
  await expect(panel.getByRole('heading', { name: `Experiment: ${experimentId}` })).toBeVisible();
  await expect(panel.getByRole('button', { name: 'Compare arms' })).toBeEnabled();
  await expect(panel.getByRole('region', { name: 'Bayesian comparison results' })).toHaveCount(0);
});

for (const method of ['confidence_sequence', 'sprt'] as const) {
  test(`Studio 04 preregisters ${method} and waits for the assignment-order prefix`, async ({ page }) => {
    await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
    const experimentId = `monitor-${randomUUID()}`;
    const path = `${root}/${experimentId}`;
    const headers = { 'X-API-Key': apiKey! };
    await page.goto('/');
    await page.locator('[data-studio="04"]').click();
    const panel = page.getByRole('region', { name: 'Experiment Lab · A/B/n' });
    await panel.getByRole('button', { name: 'Open Experiment Lab' }).click();
    const register = panel.getByRole('form', { name: 'Register experiment' });
    await register.getByLabel('Experiment ID').fill(experimentId);
    await register.getByRole('radio', { name: method === 'sprt' ? 'Sequential probability ratio test (SPRT)' : 'Anytime-valid confidence sequence' }).check();
    await register.getByLabel('Monitored arm').selectOption('control');
    await register.getByLabel('Maximum monitored trials').fill('2');
    if (method === 'sprt') {
      await register.getByLabel('Alpha (0.001–0.5)').fill('0.2');
      await register.getByLabel('Null success probability').fill('0.2');
      await register.getByLabel('Alternative success probability').fill('0.8');
    }
    await register.getByRole('button', { name: 'Register experiment' }).click();
    await expect(panel.getByRole('heading', { name: `Experiment: ${experimentId}` })).toBeVisible();

    const chosen: string[] = [];
    for (let i = 0; i < 48 && chosen.length < 2; i++) {
      const ref = randomUUID();
      const response = await page.request.post(`${path}/assignment`, { headers, data: { unit_ref: ref } });
      expect(response.ok()).toBe(true);
      if ((await response.json()).arm === 'control') chosen.push(ref);
    }
    expect(chosen).toHaveLength(2);
    const late = await page.request.post(`${path}/outcome`, { headers, data: { unit_ref: chosen[1], value: 1 } });
    expect(late.ok()).toBe(true);
    const load = panel.getByRole('button', { name: 'Load sequential snapshot' });
    await load.click();
    const report = panel.getByRole('region', { name: 'Sequential monitoring · control' });
    await expect(report.getByText('Assignment-order prefix: 0 / 2 monitored trials.')).toBeVisible();
    await expect(report.getByText(/earliest missing outcome/)).toBeVisible();

    const unit = panel.getByRole('form', { name: 'Experiment unit' });
    await unit.getByLabel('Unit reference (UUID v4)').fill(chosen[0]);
    await unit.getByRole('button', { name: 'Record outcome' }).click();
    await expect(panel.getByText(/Recorded outcome 1 for control/)).toBeVisible();
    await expect(report).toHaveCount(0);
    await load.click();
    await expect(report.getByText('Assignment-order prefix: 2 / 2 monitored trials.')).toBeVisible();
    await expect(report.getByText(/registered monitoring limit was reached/)).toBeVisible();
    await expect(report.getByText(method === 'sprt' ? /Null boundary crossed/ : /Anytime-valid 95.00% interval/)).toBeVisible();
    if (method === 'sprt') await expect(report.getByText(/SPRT probabilities: null 0.2, alternative 0.8/)).toBeVisible();
  });
}

test('Studio 04 freezes CUPED history, timestamps the covariate before assignment, and releases one fixed-horizon result', async ({ page }) => {
  await page.addInitScript((key) => localStorage.setItem('omniforge_api_key', key), apiKey!);
  const id = `cuped-${randomUUID()}`;
  const path = `${root}/${id}`;
  const headers = { 'X-API-Key': apiKey! };
  const horizon = 32;
  const historical = [[-2, 0], [-1, 1], [0, 0], [2, 1], [4, 1]].map(([x, y]) => `${randomUUID()},${x},${y}`);
  await page.goto('/');
  await page.locator('[data-studio="04"]').click();
  const panel = page.getByRole('region', { name: 'Experiment Lab · A/B/n' });
  await panel.getByRole('button', { name: 'Open Experiment Lab' }).click();
  const form = panel.getByRole('form', { name: 'Register experiment' });
  await form.getByLabel('Experiment ID').fill(id);
  await form.getByLabel('Register a CUPED adjustment').check();
  await expect(form.getByRole('radio', { name: 'Anytime-valid confidence sequence' })).toHaveCount(0);
  await form.getByLabel('CUPED covariate name').fill('prior visits');
  await form.getByLabel('Historical cohort close (ISO timestamp with time zone)').fill('2024-01-01T12:00:00Z');
  await form.getByLabel('Fixed total assignments').fill(String(horizon));
  await form.getByLabel('Historical CUPED pairs').fill(['unit_ref,covariate,outcome', ...historical].join('\n'));
  await form.getByLabel(/I confirm this is a separate historical cohort/).check();
  await form.getByRole('button', { name: 'Register experiment' }).click();
  const report = panel.getByRole('region', { name: 'Fixed-horizon CUPED analysis' });
  await expect(report.getByText(/0 of 32 fixed assignments/)).toBeVisible();
  await expect(report.getByText(/Frozen fit on 5 historical pairs/)).toBeVisible();
  await expect(panel.getByRole('button', { name: 'Compare raw arms (Bayesian)' })).toBeDisabled();
  await expect(panel.getByRole('button', { name: 'Load sequential snapshot' })).toHaveCount(0);

  const unit = panel.getByRole('form', { name: 'Experiment unit' });
  const ref = randomUUID();
  await unit.getByLabel('Unit reference (UUID v4)').fill(ref);
  await unit.getByRole('button', { name: 'Assign unit' }).click();
  await expect(panel.getByRole('alert')).toContainText('must precede assignment');
  await unit.getByLabel('Pre-assignment covariate value').fill('2.5');
  await unit.getByRole('button', { name: 'Record CUPED covariate' }).click();
  await expect(panel.getByText('Covariate recorded by the server at', { exact: false })).toBeVisible();
  await unit.getByRole('button', { name: 'Assign unit' }).click();
  await expect(report.getByText(/1 of 32 fixed assignments/)).toBeVisible();
  await unit.getByLabel('Pre-assignment covariate value').fill('5');
  await unit.getByRole('button', { name: 'Record CUPED covariate' }).click();
  await expect(panel.getByRole('alert')).toContainText('immutable');

  for (let i = 1; i < horizon; i++) {
    const next = randomUUID();
    expect((await page.request.post(`${path}/cuped/covariate`, { headers, data: { unit_ref: next, value: i / 5 } })).ok()).toBe(true);
    expect((await page.request.post(`${path}/assignment`, { headers, data: { unit_ref: next } })).ok()).toBe(true);
    expect((await page.request.post(`${path}/outcome`, { headers, data: { unit_ref: next, value: i % 2 } })).ok()).toBe(true);
  }
  await panel.getByRole('button', { name: 'Refresh counts' }).click();
  await expect(report.getByText(/32 of 32 fixed assignments · 31 recorded outcomes/)).toBeVisible();
  await expect(report.getByText(/Enrollment is closed/)).toBeVisible();
  await expect(report.getByText('Two-sided p-value')).toHaveCount(0);
  await expect(panel.getByText('Withheld', { exact: true })).toHaveCount(2);
  await unit.getByRole('button', { name: 'Record outcome' }).click();
  await expect(report.getByText('CUPED adjusted difference')).toBeVisible();
  await expect(report.getByText('95% Welch interval')).toBeVisible();
  await expect(report.getByText('Two-sided p-value')).toBeVisible();
  await expect(panel.getByRole('button', { name: 'Compare raw arms (Bayesian)' })).toBeEnabled();
  await panel.getByLabel('Saved experiments').selectOption('');
  await expect(report).toHaveCount(0);
  await panel.getByLabel('Saved experiments').selectOption(id);
  await expect(report.getByText('CUPED adjusted difference')).toBeVisible();
});

import { expect, test } from '@playwright/test';
import type { Browser, Page } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';

const OUT = path.join(import.meta.dirname, '../test-results/screens');
const PHONE = { width: 390, height: 844 };
const DAY = 24 * 60 * 60 * 1000;
const NOW = Date.parse('2026-12-30T03:00:00Z');
const JOURNAL = [
  [2, 'Kemerahan tinggal sedikit, sudah tidak gatal.'],
  [3, 'Lebih baik sejak ganti sabun tangan.'],
  [5, 'Kering lagi setelah mencuci piring tanpa sarung tangan.'],
  [6, 'Gatal terutama malam hari.'],
  [7, 'Mulai muncul kemerahan di sela jari.'],
].map(([level, note], i) => ({
  id: `sample-${i}`,
  date: new Date(NOW - i * 3 * DAY).toISOString(),
  area: 'Tangan',
  level,
  note,
}));

async function open(browser: Browser, url: string, viewport = PHONE) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 2, reducedMotion: 'reduce' });
  await page.clock.setFixedTime(NOW);
  // The app lowers the resolution of the skin on machines without a GPU, such as CI.
  await page.route('**/src/skin/renderer.ts*', async (route) => {
    const response = await route.fetch();
    const code = await response.text();
    expect(code).toContain('probe(canvas, gl, at) > 6');
    await route.fulfill({
      response,
      body: code.replace('probe(canvas, gl, at) > 6', 'false'),
    });
  });
  await page.addInitScript(
    (entries) => localStorage.setItem('dermascan.journal.v1', entries),
    JSON.stringify(JOURNAL),
  );
  await page.goto(url);
  return page;
}
async function shoot(page: Page, name: string) {
  await page.evaluate(() => document.fonts.ready);
  await expect
    .poll(
      () =>
        page.evaluate(
          () =>
            [...document.querySelectorAll('canvas')].filter((c) => {
              const box = c.getBoundingClientRect();
              return box.bottom > 0 && box.top < innerHeight && !('ready' in c.dataset);
            }).length,
        ),
      { timeout: 60_000 },
    )
    .toBe(0);
  await page.waitForTimeout(500);
  await page.screenshot({ path: `${OUT}/${name}.png` });
}
/** Puts a heading just under the app bar. */
const scrollTo = (page: Page, text: string) =>
  page
    .getByText(text, { exact: true })
    .first()
    .evaluate((el) => window.scrollTo(0, el.getBoundingClientRect().top + scrollY - 96));

test('README pictures', async ({ browser }) => {
  await mkdir(OUT, { recursive: true });

  await shoot(await open(browser, '/', { width: 1280, height: 800 }), 'home-desktop');
  await shoot(await open(browser, '/'), 'home-phone');

  const check = await open(browser, '/periksa');
  await check.getByLabel('Tidak ada satu pun').check();
  await check.getByRole('button', { name: 'Lanjut ke keluhan' }).click();
  await check.getByRole('radio', { name: 'Kaki' }).check();
  await check.getByLabel('Bercak atau garis gelap baru').check();
  await check.getByLabel('Beberapa minggu').check();
  await scrollTo(check, 'Apa yang kamu rasakan atau lihat?');
  await check.evaluate(() => scrollBy(0, 330));
  await shoot(check, 'complaint');
  await scrollTo(check, 'Ceritakan keluhannya');
  await shoot(check, 'body-map');
  await check.getByRole('button', { name: 'Lihat saran' }).click();
  await expect(check.getByRole('heading', { level: 1 })).toHaveText(/dokter kulit/);
  await shoot(check, 'advice');

  await shoot(await open(browser, '/jurnal'), 'journal');

  await shoot(await open(browser, '/panduan/dark-acral'), 'guide');

  const method = await open(browser, '/cara-kerja');
  await scrollTo(method, 'Seberapa jauh modelnya bisa dipercaya?');
  await shoot(method, 'method');
});

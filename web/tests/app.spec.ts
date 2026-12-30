import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';
import type { Page } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import path from 'node:path';

const PHOTO = path.join(import.meta.dirname, 'synthetic.png');
const PAGES = ['/', '/periksa', '/contoh', '/panduan', '/panduan/acne', '/jurnal', '/cara-kerja'];
const checked = {
  id: 'test',
  status: 'checked',
  reason: 'model_off',
  quality: { width: 640, height: 480, issues: [] as string[] },
  candidates: [] as { code: string; name: string; score: number }[],
  needs_review: false,
  attention: null as number[][] | null,
};
const matched = {
  ...checked,
  status: 'matched',
  reason: null,
  candidates: [
    { code: 'mel', name: 'Melanoma', score: 0.52 },
    { code: 'nv', name: 'Tahi lalat biasa', score: 0.4 },
    { code: 'bkl', name: 'Keratosis jinak', score: 0.05 },
  ],
  needs_review: true,
  attention: [
    [0, 0.2],
    [1, 0.4],
  ],
};

test.beforeEach(async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  page.on('pageerror', (error) => {
    throw error;
  });
});

const next = (page: Page, name: string | RegExp) => page.getByRole('button', { name }).click();
async function toComplaint(page: Page) {
  await page.goto('/periksa');
  await page.getByLabel('Tidak ada satu pun').check();
  await next(page, 'Lanjut ke keluhan');
}
async function describeItch(page: Page) {
  await page.getByRole('radio', { name: 'Wajah' }).check();
  await page.getByLabel('Gatal').check();
  await page.getByLabel('Beberapa hari').check();
}
async function toPhoto(page: Page) {
  await toComplaint(page);
  await describeItch(page);
  await next(page, 'Lanjut ke foto');
}
async function modelOn(page: Page) {
  await page.route('**/api/v1/model', (route) =>
    route.fulfill({ json: { available: true, domain: 'dermoscopy' } }),
  );
}
async function addPhoto(page: Page) {
  await page.locator('#photo').setInputFiles(PHOTO);
  await page.getByLabel('Dermatoskop').check();
  await page.getByRole('checkbox').last().check();
}
const title = (page: Page) => page.getByRole('heading', { level: 1 });

test('home: lens, skin tones and shortcuts work', async ({ page }) => {
  await page.goto('/');
  await expect(title(page)).toHaveText(/Ada yang\s*berubah\s*di kulitmu\?/);
  await expect(page.getByRole('status')).toContainText('Tahi lalat');
  await page.getByRole('button', { name: 'Jerawat' }).click();
  await expect(page.getByRole('status')).toContainText('Jangan dipencet');

  const lens = page.getByRole('button', { name: /Lensa pembesar/ });
  const before = await lens.boundingBox();
  await lens.press('ArrowLeft');
  await expect.poll(async () => (await lens.boundingBox())!.x).toBeLessThan(before!.x);

  await page.getByLabel('Gelap', { exact: true }).check();
  await page.goto('/panduan');
  await page.goBack();
  await page.getByRole('link', { name: 'Kuku berubah' }).click();
  await page.getByLabel('Tidak ada satu pun').check();
  await next(page, 'Lanjut ke keluhan');
  await expect(page.getByLabel('Kuku berubah')).toBeChecked();
});

test('lens can be dragged with a pointer', async ({ page }) => {
  await page.goto('/');
  const lens = page.getByRole('button', { name: /Lensa pembesar/ });
  await lens.scrollIntoViewIfNeeded();
  const box = (await lens.boundingBox())!;
  const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x - 60, y + 30, { steps: 3 });
  await page.mouse.up();
  await expect.poll(async () => Math.round((await lens.boundingBox())!.x - box.x)).toBe(-60);
});

test('a danger sign gives emergency advice without any request', async ({ page }) => {
  await page.goto('/periksa');
  const api: string[] = [];
  page.on('request', (r) => r.url().includes('/api/') && api.push(r.url()));
  await page.getByLabel(/Sulit bernapas/).check();
  await expect(page.getByRole('alert')).toContainText('IGD');
  await next(page, /Lihat|Lanjut/);
  await expect(title(page)).toHaveText('Pergi ke IGD sekarang');
  await expect(page.getByRole('link', { name: 'Telepon 119' })).toHaveAttribute('href', 'tel:119');
  await expect(page.locator('input[type=file]')).toHaveCount(0);
  expect(api).toEqual([]);
});

test('missing answers are explained and focused', async ({ page }) => {
  await page.goto('/periksa');
  await next(page, 'Lanjut ke keluhan');
  await expect(page.getByText('Pilih salah satu, atau pilih')).toBeVisible();
  await expect(page.getByLabel(/Sulit bernapas/)).toBeFocused();
  await page.getByLabel('Tidak ada satu pun').check();
  await next(page, 'Lanjut ke keluhan');
  await next(page, 'Lanjut ke foto');
  await expect(page.getByText('Pilih bagian tubuh yang terkena.')).toBeVisible();
  await expect(page.getByText('Pilih minimal satu keluhan.')).toBeVisible();
  await expect(page.getByText('Pilih sejak kapan keluhan muncul.')).toBeVisible();
  await page.goto('/periksa?langkah=hasil');
  await expect(title(page)).toHaveText('Apakah kamu mengalami salah satu dari ini?');
});

test('result without a photo, then into the journal', async ({ page }) => {
  await toPhoto(page);
  await next(page, /Lihat saran/);
  await expect(title(page)).toHaveText('Rawat di rumah dan pantau');
  await expect(title(page)).toBeFocused();
  await expect(page.getByRole('heading', { name: 'Hasil foto' })).toHaveCount(0);
  await next(page, 'Catat di jurnal');
  await expect(page.getByLabel('Apa yang berubah?')).toHaveValue(/Gatal\. Sejak: beberapa hari/);
  await expect(page.getByLabel('Bagian tubuh')).toHaveValue('Wajah');
  await page.goBack();
  await expect(title(page)).toHaveText('Rawat di rumah dan pantau');
  await next(page, 'Ubah jawaban');
  await expect(page.getByLabel('Gatal')).toBeChecked();
});

test('the body map selects the same answer as the list', async ({ page }) => {
  await toComplaint(page);
  await page.locator('.region').nth(3).click();
  await expect(page.getByRole('radio', { name: 'Dada dan perut' })).toBeChecked();
});

test('a changing mole skips the photo step', async ({ page }) => {
  await toComplaint(page);
  await describeItch(page);
  await page.getByLabel('Tahi lalat berubah').check();
  await next(page, /Lihat saran/);
  await expect(title(page)).toHaveText('Buat janji dengan dokter kulit');
});

test('without a model the photo stays on the device', async ({ page }) => {
  const sent: string[] = [];
  page.on('request', (r) => r.method() === 'POST' && sent.push(r.url()));
  await page.route('**/api/v1/model', (route) => route.abort());
  await toPhoto(page);
  await page.locator('#photo').setInputFiles(PHOTO);
  await expect(page.getByText('Foto ini tidak dikirim ke mana pun.')).toBeVisible();
  await expect(page.getByText('Saya setuju')).toHaveCount(0);
  await next(page, 'Lihat saran');
  await expect(page.getByRole('heading', { name: 'Hasil foto' })).toBeVisible();
  await expect(page.getByText('hanya diperiksa di perangkatmu')).toBeVisible();
  expect(sent).toEqual([]);
});

test('an ordinary camera photo is not sent to the dermoscopy model', async ({ page }) => {
  const sent: string[] = [];
  page.on('request', (r) => r.method() === 'POST' && sent.push(r.url()));
  await modelOn(page);
  await toPhoto(page);
  await page.locator('#photo').setInputFiles(PHOTO);
  await expect(page.getByText('hanya mengenali foto dermatoskop')).toBeVisible();
  await next(page, 'Lihat saran');
  await expect(page.getByRole('heading', { name: 'Hasil foto' })).toBeVisible();
  expect(sent).toEqual([]);
});

test('photo needs consent, and only the photo is sent', async ({ page }) => {
  await modelOn(page);
  let body = '';
  await page.route('**/api/v1/photo', async (route) => {
    body = route.request().postDataBuffer()!.toString('latin1');
    await route.fulfill({ json: matched });
  });
  await toPhoto(page);
  await page.locator('#photo').setInputFiles(PHOTO);
  await expect(page.getByLabel('Pemeriksaan foto')).toContainText('Ketajaman');
  await page.getByLabel('Dermatoskop').check();
  await next(page, /^Kirim foto/);
  await expect(page.getByText('Centang persetujuan ini')).toBeVisible();
  await page.getByRole('checkbox').last().check();
  await next(page, /^Kirim foto/);

  await expect(title(page)).toHaveText('Buat janji dengan dokter kulit');
  await expect(page.getByText('Ini bukan diagnosis.')).toBeVisible();
  await expect(page.locator('.matches li')).toHaveCount(3);
  await expect(page.locator('.attention')).toBeVisible();
  await page.getByLabel('Tampilkan area yang dilihat model').uncheck();
  await expect(page.locator('.attention')).toHaveCount(0);
  const names = [...body.matchAll(/; name="([^"]+)"/g)].map((m) => m[1]);
  expect(names.sort()).toEqual(['consent', 'file', 'image_kind']);
});

test('a failed upload keeps the advice and can be retried', async ({ page }) => {
  await modelOn(page);
  const replies = [
    { status: 503, json: { detail: 'Layanan foto sedang penuh. Coba lagi sebentar.' } },
    { status: 200, json: { status: 'matched' } },
    { status: 200, json: checked },
  ];
  await page.route('**/api/v1/photo', (route) => route.fulfill(replies.shift()!));
  await toPhoto(page);
  await addPhoto(page);
  await next(page, /^Kirim foto/);
  await expect(page.getByRole('alert')).toContainText('sedang penuh');
  await expect(title(page)).toHaveText('Rawat di rumah dan pantau');
  await next(page, 'Coba kirim lagi');
  await expect(page.getByRole('alert')).toContainText('tidak lengkap');
  await next(page, 'Coba kirim lagi');
  await expect(page.getByText('Model riset sedang tidak aktif')).toBeVisible();
});

test('unclear and unusable photos ask for another one', async ({ page }) => {
  await modelOn(page);
  await page.route('**/api/v1/photo', (route) =>
    route.fulfill({
      json: {
        ...checked,
        status: 'retake',
        reason: null,
        quality: { ...checked.quality, issues: ['Foto buram.'] },
      },
    }),
  );
  await toPhoto(page);
  await page
    .locator('#photo')
    .setInputFiles({ name: 'a.pdf', mimeType: 'application/pdf', buffer: Buffer.from('x') });
  await expect(page.getByText('File ini bukan JPG, PNG, atau WebP.')).toBeVisible();
  await page
    .locator('#photo')
    .setInputFiles({ name: 'a.png', mimeType: 'image/png', buffer: Buffer.from('not an image') });
  await expect(page.getByText('Foto ini tidak bisa dibuka.')).toBeVisible();
  await addPhoto(page);
  await next(page, /^Kirim foto/);
  await expect(page.getByText('Foto buram.')).toBeVisible();
  await next(page, 'Ganti foto');
  await page.getByRole('button', { name: 'Hapus foto' }).click();
  await expect(page.getByText('Pilih atau letakkan foto')).toBeVisible();
});

test('the example makes no API request', async ({ page }) => {
  const api: string[] = [];
  page.on('request', (r) => r.url().includes('/api/') && api.push(r.url()));
  await page.goto('/');
  await page.getByRole('link', { name: 'Lihat contoh hasil' }).click();
  await expect(page.getByText('Contoh hasil dari kasus rekaan.')).toBeVisible();
  await expect(title(page)).toHaveText('Rawat di rumah dan pantau');
  expect(api).toEqual([]);
});

test('guides can be searched, filtered and opened', async ({ page }) => {
  await page.goto('/panduan');
  await expect(page.locator('.guide-grid li')).toHaveCount(14);
  await page.getByLabel('Cari panduan').fill('jerawat komedo');
  await expect(page.locator('.guide-grid li')).toHaveCount(1);
  await page.locator('.guide-grid a').first().click();
  await expect(title(page)).toHaveText('Jerawat: rawat dengan lembut');
  await expect(page.getByRole('heading', { name: 'Kapan ke dokter' })).toBeVisible();
  await page.goBack();
  await expect(page.getByLabel('Cari panduan')).toHaveValue('jerawat komedo');
  await page.getByLabel('Cari panduan').fill('zzzz');
  await expect(page.locator('.guide-grid li')).toHaveCount(0);
  await page.goto('/panduan/tidak-ada');
  await expect(page.getByRole('link', { name: /panduan/i }).first()).toBeVisible();
});

test('journal: write, edit, keep, export and delete', async ({ page }) => {
  await page.goto('/jurnal');
  await next(page, 'Simpan catatan');
  await expect(page.getByRole('alert')).toContainText('Tulis catatannya dulu');
  for (const [note, level] of [
    ['Pipi kering', '6'],
    ['Sudah membaik', '2'],
  ]) {
    await page.getByLabel('Apa yang berubah?').fill(note);
    await page.getByRole('slider').fill(level);
    await next(page, 'Simpan catatan');
    await expect(page.locator('.entries li').first()).toContainText(note);
  }
  await expect(page.locator('.entries .plot svg')).toBeVisible();
  expect(await page.evaluate(() => localStorage.length)).toBe(0);

  await page.getByLabel(/Simpan di perangkat ini/).check();
  await page.reload();
  await expect(page.locator('.entries ol > li')).toHaveCount(2);
  await page.getByRole('button', { name: 'Ubah' }).first().click();
  await page.getByLabel('Apa yang berubah?').fill('Sembuh');
  await next(page, 'Simpan perubahan');
  await expect(page.locator('.entries li').first()).toContainText('Sembuh');

  const waiting = page.waitForEvent('download');
  await next(page, 'Unduh');
  const file = await readFile((await (await waiting).path())!, 'utf8');
  expect(file).toContain('Sembuh');
  expect(file).toContain('6 dari 10');

  const remove = page.getByRole('button', { name: /^Hapus catatan/ }).first();
  await remove.click();
  await expect(page.getByRole('button', { name: 'Batal' })).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await remove.click();
  await page.getByRole('dialog').getByRole('button', { name: 'Hapus catatan' }).click();
  await expect(page.locator('.entries ol > li')).toHaveCount(1);

  await page.getByLabel(/Simpan di perangkat ini/).click();
  await page.getByRole('button', { name: 'Hapus salinan' }).click();
  await expect(page.getByLabel(/Simpan di perangkat ini/)).not.toBeChecked();
  expect(await page.evaluate(() => localStorage.length)).toBe(0);
});

test('journal still reads entries saved by the previous version', async ({ page }) => {
  await page.addInitScript(() =>
    localStorage.setItem(
      'dermascan.journal.v1',
      JSON.stringify([
        {
          id: 'a',
          date: '2026-01-02T00:00:00Z',
          area: 'Wajah',
          feeling: 'Lebih nyaman',
          note: 'Lama',
        },
      ]),
    ),
  );
  await page.goto('/jurnal');
  await expect(page.locator('.entries li')).toContainText('Lebih nyaman');
});

test('old addresses and unknown pages lead somewhere useful', async ({ page }) => {
  for (const [from, to] of [
    ['/analisis', '/periksa'],
    ['/demo', '/contoh'],
    ['/pendekatan', '/cara-kerja'],
  ]) {
    await page.goto(from);
    await expect(page).toHaveURL(to);
  }
  await page.goto('/entah');
  await expect(title(page)).toHaveText('Halaman ini tidak ada');
});

test('how it works shows the misses and the old leak', async ({ page }) => {
  await page.goto('/cara-kerja#model');
  await expect(page.locator('#model')).toBeInViewport();
  await expect(page.getByRole('row', { name: /Melanoma/ })).toContainText(/\d+% sampai \d+%/);
  await expect(page.getByText('94% foto uji dari kamera biasa')).toBeVisible();
});

for (const route of PAGES)
  test(`${route} is accessible and fits every width`, async ({ page }) => {
    await page.goto(route);
    await expect(title(page)).toBeVisible();
    const report = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa'])
      .analyze();
    expect(report.violations.map((v) => `${v.id}: ${v.nodes[0].html}`)).toEqual([]);
    for (const width of [320, 768, 1024, 1440]) {
      await page.setViewportSize({ width, height: 800 });
      // The first frame after a resize can still use the old media queries.
      await expect
        .poll(
          () =>
            page.evaluate(
              () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
            ),
          { message: `${width}px` },
        )
        .toBeLessThanOrEqual(0);
    }
  });

test('every step of the check is accessible', async ({ page }) => {
  await modelOn(page);
  await page.route('**/api/v1/photo', (route) => route.fulfill({ json: matched }));
  const scan = async () =>
    expect(
      (await new AxeBuilder({ page }).analyze()).violations.map(
        (v) => `${v.id}: ${v.nodes[0].html}`,
      ),
    ).toEqual([]);
  await toComplaint(page);
  await scan();
  await describeItch(page);
  await next(page, 'Lanjut ke foto');
  await addPhoto(page);
  await expect(page.getByLabel('Pemeriksaan foto')).toContainText('Ukuran');
  await scan();
  await next(page, /^Kirim foto/);
  await expect(page.locator('.matches li')).toHaveCount(3);
  await scan();
});

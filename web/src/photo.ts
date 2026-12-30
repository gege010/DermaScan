import rules from '../../content/photo-rules.json';

export type PhotoResult = {
  id: string;
  status: 'retake' | 'checked' | 'matched';
  reason: 'model_off' | 'out_of_scope' | 'model_failed' | null;
  quality: { width: number; height: number; issues: string[] };
  candidates: { code: string; name: string; score: number }[];
  needs_review: boolean;
  attention: number[][] | null;
};
/** What the server could do with a photo. Off unless the operator turned the model on. */
export type Model = { available: boolean; domain: string | null };
export type Check = { id: string; label: string; ok: boolean; fix: string };

export function fileProblem(file: File): string | null {
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type))
    return 'File ini bukan JPG, PNG, atau WebP. Pilih foto lain.';
  if (!file.size) return 'File ini kosong. Pilih foto lain.';
  if (file.size > rules.max_bytes)
    return 'Ukuran foto lebih dari 10 MB. Pilih foto yang lebih kecil.';
  return null;
}

function grayscale(image: ImageBitmap, max: number, exact?: number) {
  const scale = Math.min(1, max / Math.max(image.width, image.height));
  const width = exact ?? Math.max(3, Math.round(image.width * scale));
  const height = exact ?? Math.max(3, Math.round(image.height * scale));
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d', { willReadFrequently: true })!;
  context.imageSmoothingQuality = 'high';
  context.drawImage(image, 0, 0, width, height);
  const { data } = context.getImageData(0, 0, width, height);
  const gray = new Float32Array(width * height);
  for (let i = 0; i < gray.length; i++)
    gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
  return { gray, width, height };
}
function stats(values: ArrayLike<number>) {
  let sum = 0;
  let squares = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
    squares += values[i] ** 2;
  }
  const mean = sum / values.length;
  return { mean, variance: squares / values.length - mean ** 2 };
}

/** Same thresholds as the server, measured on the device before anything is sent. */
export async function inspect(file: File): Promise<Check[]> {
  const image = await createImageBitmap(file);
  try {
    const { mean, variance } = stats(grayscale(image, 256, 256).gray);
    const { gray, width, height } = grayscale(image, 512);
    const edges: number[] = [];
    for (let y = 1; y < height - 1; y++)
      for (let x = 1; x < width - 1; x++) {
        const i = y * width + x;
        edges.push(gray[i - 1] + gray[i + 1] + gray[i - width] + gray[i + width] - 4 * gray[i]);
      }
    const flat = Math.sqrt(variance) < rules.min_contrast;
    return [
      {
        id: 'light',
        label: 'Cahaya',
        ok: mean >= rules.min_brightness && mean <= rules.max_brightness,
        fix:
          mean < rules.min_brightness
            ? 'Terlalu gelap, dekati jendela'
            : 'Terlalu terang, matikan flash',
      },
      {
        id: 'sharp',
        label: 'Ketajaman',
        ok: !flat && stats(edges).variance >= rules.min_sharpness,
        fix: flat ? 'Detail kulit tidak terlihat' : 'Buram, ketuk layar untuk fokus',
      },
      {
        id: 'size',
        label: 'Ukuran',
        ok:
          Math.min(image.width, image.height) >= rules.min_side &&
          image.width * image.height <= rules.max_pixels,
        fix:
          image.width * image.height > rules.max_pixels
            ? 'Terlalu besar, maksimal 20 megapiksel'
            : 'Terlalu kecil, pakai foto asli',
      },
    ];
  } finally {
    image.close();
  }
}

function valid(data: PhotoResult | null): data is PhotoResult {
  return (
    !!data &&
    ['retake', 'checked', 'matched'].includes(data.status) &&
    typeof data.needs_review === 'boolean' &&
    Number.isFinite(data.quality?.width) &&
    Array.isArray(data.quality.issues) &&
    Array.isArray(data.candidates) &&
    data.candidates.every((c) => typeof c?.name === 'string' && Number.isFinite(c.score)) &&
    (data.attention === null ||
      (Array.isArray(data.attention) && data.attention.every((row) => Array.isArray(row))))
  );
}

const OFF: Model = { available: false, domain: null };
/** Asked before the photo step offers an upload. No answer counts as no model. */
export async function modelInfo(): Promise<Model> {
  try {
    const response = await fetch('/api/v1/model', { signal: AbortSignal.timeout(5000) });
    const data = response.ok ? await response.json() : null;
    return data?.available === true && typeof data.domain === 'string' ? data : OFF;
  } catch {
    return OFF;
  }
}

export async function sendPhoto(file: File, kind: string, signal: AbortSignal) {
  const body = new FormData();
  body.set('consent', 'true');
  body.set('image_kind', kind);
  body.set('file', file);
  let response: Response;
  try {
    response = await fetch('/api/v1/photo', { method: 'POST', body, signal });
  } catch (cause) {
    if (signal.aborted) throw cause;
    throw new Error('Layanan foto tidak terhubung. Periksa koneksi, lalu coba lagi.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok)
    throw new Error(
      typeof data?.detail === 'string'
        ? data.detail
        : response.status === 429
          ? 'Terlalu banyak foto dikirim. Coba lagi dalam satu menit.'
          : response.status === 413
            ? 'Ukuran foto lebih dari 10 MB. Pilih foto yang lebih kecil.'
            : 'Layanan foto belum merespons. Coba lagi sebentar.',
    );
  if (!valid(data)) throw new Error('Jawaban layanan foto tidak lengkap. Coba lagi.');
  return data;
}

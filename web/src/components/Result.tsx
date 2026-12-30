import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { guideFor, guidesForSymptoms } from '../guides';
import report from '../../../content/model-report.json';
import type { Check, PhotoResult } from '../photo';
import type { Answers, Guidance } from '../triage';
import { Choice } from './Controls';
import Icon from './Icon';
import Skin from './Skin';
import Story from './Story';

export type PhotoState =
  | { state: 'none' }
  | { state: 'local'; checks: Check[] }
  | { state: 'loading' }
  | { state: 'error'; message: string }
  | { state: 'done'; result: PhotoResult };

const LEVELS = {
  selfcare: 'Rawat sendiri',
  consult: 'Konsultasi',
  review: 'Dokter kulit',
  today: 'Hari ini',
  urgent: 'IGD',
} as const;

/** Melanomas in the test set that would not have been sent to a dermatologist. */
const missed = Math.round(100 * (1 - report.current.review.melanoma_sensitivity.value));

const ICONS = { do: 'check', avoid: 'close', watch: 'schedule' } as const;
function List({
  title,
  items,
  kind,
}: {
  title: string;
  items: string[];
  kind: 'do' | 'avoid' | 'watch';
}) {
  if (!items.length) return null;
  return (
    <section className={kind}>
      <h2>{title}</h2>
      <ul>
        {[...new Set(items)].map((item) => (
          <li key={item}>
            <span className="bullet" aria-hidden="true">
              <Icon name={ICONS[kind]} size={18} />
            </span>
            {item}
          </li>
        ))}
      </ul>
    </section>
  );
}

function Attention({ grid }: { grid: number[][] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    canvas.width = grid[0].length;
    canvas.height = grid.length;
    const context = canvas.getContext('2d')!;
    const image = context.createImageData(canvas.width, canvas.height);
    grid.flat().forEach((v, i) => image.data.set([0, 79, 88, Math.round(v * 210)], i * 4));
    context.putImageData(image, 0, 0);
  }, [grid]);
  return <canvas ref={ref} className="attention" aria-hidden="true" />;
}

function Photo({
  photo,
  preview,
  onRetry,
  onReplace,
}: {
  photo: PhotoState;
  preview: string;
  onRetry?: () => void;
  onReplace?: () => void;
}) {
  const [overlay, setOverlay] = useState(true);
  if (photo.state === 'none') return null;
  const result = photo.state === 'done' ? photo.result : null;
  const unclear = photo.state === 'local' ? photo.checks.filter((c) => !c.ok) : [];
  const guide = result?.candidates[0] && guideFor(result.candidates[0].code);
  return (
    <section
      className="photo-result"
      aria-labelledby="photo-title"
      aria-busy={photo.state === 'loading'}
    >
      {preview && (
        <figure>
          <div className="photo-frame">
            <img src={preview} alt="Foto kulit yang kamu pilih" />
            {result?.attention && overlay && <Attention grid={result.attention} />}
          </div>
          {result?.attention && (
            <Choice
              type="switch"
              className="setting"
              checked={overlay}
              onChange={() => setOverlay(!overlay)}
            >
              Tampilkan area yang dilihat model
            </Choice>
          )}
        </figure>
      )}
      <div role={photo.state === 'error' ? 'alert' : 'status'}>
        <h2 id="photo-title">Hasil foto</h2>
        {photo.state === 'local' && !unclear.length && (
          <p>
            Fotonya cukup terang dan tajam untuk ditunjukkan ke dokter. Foto hanya diperiksa di
            perangkatmu dan tidak dikirim ke mana pun.
          </p>
        )}
        {unclear.length > 0 && (
          <>
            <p>Foto ini belum cukup jelas untuk ditunjukkan ke dokter.</p>
            <ul>
              {unclear.map((c) => (
                <li key={c.id}>
                  {c.label}: {c.fix.toLowerCase()}
                </li>
              ))}
            </ul>
            <button type="button" className="button tonal" onClick={onReplace}>
              Ganti foto
            </button>
          </>
        )}
        {photo.state === 'loading' && <p>Memeriksa foto. Saran di atas sudah bisa kamu ikuti.</p>}
        {photo.state === 'error' && (
          <>
            <p>{photo.message}</p>
            <p>Saran di atas tidak bergantung pada foto.</p>
            <button type="button" className="button tonal" onClick={onRetry}>
              Coba kirim lagi
            </button>
          </>
        )}
        {result?.status === 'retake' && (
          <>
            <p>Foto ini belum cukup jelas untuk diperiksa.</p>
            <ul>
              {result.quality.issues.map((issue) => (
                <li key={issue}>{issue}</li>
              ))}
            </ul>
            <button type="button" className="button tonal" onClick={onReplace}>
              Ganti foto
            </button>
          </>
        )}
        {result?.status === 'checked' && (
          <p>
            Kualitas fotonya baik ({result.quality.width} × {result.quality.height} piksel) dan bisa
            kamu tunjukkan ke dokter.{' '}
            {result.reason === 'model_off'
              ? 'Model riset sedang tidak aktif, jadi tidak ada pencocokan pola.'
              : result.reason === 'out_of_scope'
                ? 'Foto ini di luar jenis yang dikenali model, jadi tidak ada pola yang ditampilkan.'
                : 'Model gagal membaca foto ini, jadi tidak ada pola yang ditampilkan.'}
          </p>
        )}
        {result?.status === 'matched' && (
          <>
            <p>Tiga label dataset yang polanya paling mirip menurut model riset:</p>
            <ol className="matches">
              {result.candidates.map((c) => (
                <li key={c.code}>
                  <span>{c.name}</span>
                  <span>{Math.round(c.score * 100)}%</span>
                  <span className="bar" aria-hidden="true">
                    <i style={{ width: `${Math.max(1, c.score * 100)}%` }} />
                  </span>
                </li>
              ))}
            </ol>
            <p className="caution">
              <strong>Ini bukan diagnosis.</strong> Angka di atas adalah skor kemiripan, bukan
              peluang kamu mengalami kondisi tersebut. Saat diuji, model ini tidak menandai {missed}{' '}
              dari 100 melanoma. <Link to="/cara-kerja#model">Lihat batas modelnya</Link>
            </p>
            {guide && (
              <p>
                <Link to={`/panduan/${guide.id}`}>Baca: {guide.title}</Link>
              </p>
            )}
          </>
        )}
      </div>
    </section>
  );
}

export default function Result({
  answers,
  guidance,
  photo = { state: 'none' },
  preview = '',
  onRetry,
  onReplace,
}: {
  answers: Answers;
  guidance: Guidance;
  photo?: PhotoState;
  preview?: string;
  onRetry?: () => void;
  onReplace?: () => void;
}) {
  const related = guidesForSymptoms([...answers.danger, ...answers.symptoms]).slice(0, 3);
  const levels = Object.entries(LEVELS);
  const at = levels.findIndex(([id]) => id === guidance.level);
  return (
    <div className={`result level-${guidance.level}`}>
      <header className="result-head">
        <ol className="scale" aria-label={`Tingkat saran: ${LEVELS[guidance.level]}`}>
          {levels.map(([id, name], i) => (
            <li
              key={id}
              data-reached={i <= at || undefined}
              data-on={i === at || undefined}
              aria-current={i === at || undefined}
            >
              <span>{name}</span>
            </li>
          ))}
        </ol>
        <h1 id="step-title" tabIndex={-1}>
          {guidance.title}
        </h1>
        <p>{guidance.summary}</p>
        {guidance.level === 'urgent' && (
          <a className="button call" href="tel:119">
            <Icon name="call" />
            Telepon 119
          </a>
        )}
      </header>
      <div className="result-body">
        <div className="advice">
          <List kind="do" title="Lakukan sekarang" items={guidance.doNow} />
          <List kind="avoid" title="Hindari" items={guidance.avoid} />
          <List
            kind="watch"
            title={
              guidance.level === 'selfcare'
                ? 'Periksakan ke dokter bila'
                : 'Segera cari pertolongan bila'
            }
            items={guidance.watch}
          />
        </div>
        <aside className="basis">
          <h2>Dasar saran ini</h2>
          <ul>
            {guidance.reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
          {answers.area && <Story answers={answers} />}
          <p>Aturan sarannya disusun dari sumber publik dan belum ditinjau dokter.</p>
        </aside>
      </div>
      <Photo photo={photo} preview={preview} onRetry={onRetry} onReplace={onReplace} />
      {related.length > 0 && (
        <section className="related" aria-labelledby="related-title">
          <h2 id="related-title">Panduan untuk keluhanmu</h2>
          <ul>
            {related.map((g) => (
              <li key={g.id}>
                <Link to={`/panduan/${g.id}`}>
                  <Skin kind={g.skin} />
                  <span>{g.title}</span>
                  <Icon name="open" />
                </Link>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

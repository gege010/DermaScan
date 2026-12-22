import { useEffect, useRef, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { Check as Tick, ImagePlus, Trash2 } from 'lucide-react';
import BodyMap from '../components/BodyMap';
import Result from '../components/Result';
import type { PhotoState } from '../components/Result';
import { LevelSlider } from '../components/ui';
import { fileProblem, inspect, sendPhoto } from '../photo';
import type { Check as Quality } from '../photo';
import { emptyDraft, useSession } from '../session';
import type { Draft } from '../session';
import {
  DANGER,
  DURATIONS,
  SYMPTOMS,
  areaLabel,
  assess,
  describe,
  durationLabel,
  withPhoto,
} from '../triage';

const STEPS = ['Tanda bahaya', 'Keluhan', 'Foto'];
const REVIEW = ['changing_mole', 'nonhealing'];

export default function Check() {
  const { draft, setDraft, setForm } = useSession();
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [preview, setPreview] = useState('');
  const [quality, setQuality] = useState<Quality[] | null>(null);
  const [photo, setPhoto] = useState<PhotoState>({ state: 'none' });
  const [over, setOver] = useState(false);
  const request = useRef<AbortController | null>(null);
  const picker = useRef<HTMLInputElement>(null);
  const skipsPhoto = draft.symptoms.some((s) => REVIEW.includes(s));

  // A step opens only when the ones before it are answered, also after a reload.
  const answered = draft.danger.length > 0 || draft.noDanger;
  const described = draft.symptoms.length > 0 && !!draft.area && !!draft.duration;
  const asked = params.get('langkah') ?? '1';
  const step =
    asked === 'hasil' && (draft.danger.length > 0 || (draft.noDanger && described))
      ? 'hasil'
      : asked === '3' && draft.noDanger && described && !skipsPhoto
        ? '3'
        : (asked === '2' || asked === '3' || asked === 'hasil') && draft.noDanger
          ? '2'
          : '1';

  useEffect(() => {
    const symptom = params.get('gejala');
    if (!symptom) return;
    if (SYMPTOMS.some((s) => s.id === symptom))
      setDraft((d) => ({ ...d, symptoms: [...new Set([...d.symptoms, symptom])] }));
    setParams({}, { replace: true });
  }, [params, setParams, setDraft]);

  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    window.scrollTo({ top: 0, behavior: 'instant' });
    document.getElementById('step-title')?.focus({ preventScroll: true });
  }, [step]);

  useEffect(() => {
    setQuality(null);
    if (!draft.file) return setPreview('');
    const url = URL.createObjectURL(draft.file);
    let current = true;
    setPreview(url);
    inspect(draft.file)
      .then((checks) => current && setQuality(checks))
      .catch(() => {
        if (!current) return;
        change({ file: null, consent: false });
        setErrors({ photo: 'Foto ini tidak bisa dibuka. Pilih foto lain.' });
      });
    return () => {
      current = false;
      URL.revokeObjectURL(url);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft.file]);
  useEffect(() => () => request.current?.abort(), []);

  function change(patch: Partial<Draft>) {
    setDraft((d) => ({ ...d, ...patch }));
    setErrors({});
    request.current?.abort();
    setPhoto({ state: 'none' });
  }
  const go = (to: string) => setParams({ langkah: to });
  function fail(found: Record<string, string>) {
    setErrors(found);
    requestAnimationFrame(() =>
      document.querySelector<HTMLElement>('[data-error] input, [data-error] button')?.focus(),
    );
  }
  const toggle = (list: string[], id: string) =>
    list.includes(id) ? list.filter((x) => x !== id) : [...list, id];

  function choose(file?: File) {
    if (!file) return;
    const problem = fileProblem(file);
    change({ file: problem ? null : file, consent: false });
    if (problem) setErrors({ photo: problem });
  }
  async function upload() {
    if (!draft.file) return;
    request.current?.abort();
    const abort = new AbortController();
    request.current = abort;
    const timer = setTimeout(() => abort.abort('timeout'), 45000);
    setPhoto({ state: 'loading' });
    try {
      const result = await sendPhoto(draft.file, draft.imageKind, abort.signal);
      if (!abort.signal.aborted) setPhoto({ state: 'done', result });
    } catch (cause) {
      if (abort.signal.aborted && abort.signal.reason !== 'timeout') return;
      setPhoto({
        state: 'error',
        message: abort.signal.aborted
          ? 'Pemeriksaan foto terlalu lama. Coba kirim lagi.'
          : (cause as Error).message,
      });
    } finally {
      clearTimeout(timer);
    }
  }
  function next(e: FormEvent) {
    e.preventDefault();
    if (step === '1') {
      if (!answered) return fail({ danger: 'Pilih salah satu, atau pilih “Tidak ada satu pun”.' });
      return go(draft.danger.length ? 'hasil' : '2');
    }
    if (step === '2') {
      const missing: Record<string, string> = {};
      if (!draft.area) missing.area = 'Pilih bagian tubuh yang terkena.';
      if (!draft.symptoms.length) missing.symptoms = 'Pilih minimal satu keluhan.';
      if (!draft.duration) missing.duration = 'Pilih sejak kapan keluhan muncul.';
      if (Object.keys(missing).length) return fail(missing);
      return go(skipsPhoto ? 'hasil' : '3');
    }
    if (draft.file && !draft.consent)
      return fail({ consent: 'Centang persetujuan ini, atau hapus foto untuk lanjut tanpa foto.' });
    if (draft.file) void upload();
    go('hasil');
  }

  if (step === 'hasil') {
    const urgentPath = draft.danger.length > 0;
    const answers = urgentPath ? { ...draft, symptoms: [], area: '', duration: '' } : draft;
    const guidance = withPhoto(
      assess(answers),
      photo.state === 'done' && photo.result.needs_review,
    );
    return (
      <div className="container page">
        <Result
          answers={answers}
          guidance={guidance}
          photo={urgentPath || skipsPhoto ? { state: 'none' } : photo}
          preview={preview}
          onRetry={upload}
          onReplace={() => go('3')}
        />
        <div className="actions end">
          {!urgentPath && (
            <button
              type="button"
              className="button"
              onClick={() => {
                setForm({
                  note: `${describe(draft).join(', ')}. Sejak: ${durationLabel(draft.duration).toLowerCase()}. Saran DermaScan: ${guidance.title.toLowerCase()}.`,
                  area: areaLabel(draft.area),
                  level: draft.severity,
                  editing: null,
                });
                navigate('/jurnal');
              }}
            >
              Catat di jurnal
            </button>
          )}
          <button type="button" className="button quiet" onClick={() => go(urgentPath ? '1' : '2')}>
            Ubah jawaban
          </button>
          <button
            type="button"
            className="link-button"
            onClick={() => {
              change(emptyDraft);
              go('1');
            }}
          >
            Mulai dari awal
          </button>
        </div>
      </div>
    );
  }

  const index = Number(step) - 1;
  return (
    <div className="container page check">
      <form noValidate onSubmit={next}>
        <ol className="steps" aria-label="Langkah pemeriksaan">
          {STEPS.map((name, i) => (
            <li key={name} aria-current={i === index ? 'step' : undefined}>
              {i < index ? (
                <button type="button" onClick={() => go(String(i + 1))}>
                  {name}
                </button>
              ) : (
                name
              )}
            </li>
          ))}
        </ol>

        {step === '1' && (
          <Step title="Apakah kamu mengalami salah satu dari ini?">
            <fieldset className="stack" data-error={errors.danger ? '' : undefined}>
              <legend className="sr-only">Tanda bahaya</legend>
              {DANGER.map((d) => (
                <label className="option wide" key={d.id}>
                  <input
                    type="checkbox"
                    checked={draft.danger.includes(d.id)}
                    onChange={() => change({ danger: toggle(draft.danger, d.id), noDanger: false })}
                  />
                  {d.label}
                </label>
              ))}
              <label className="option wide">
                <input
                  type="checkbox"
                  checked={draft.noDanger}
                  onChange={() => change({ danger: [], noDanger: !draft.noDanger })}
                />
                Tidak ada satu pun
              </label>
              <Problem text={errors.danger} />
            </fieldset>
            {draft.danger.length > 0 && (
              <div className="alarm" role="alert">
                <strong>{assess({ ...draft, symptoms: [] }).title}.</strong>{' '}
                {assess({ ...draft, symptoms: [] }).summary}
              </div>
            )}
          </Step>
        )}

        {step === '2' && (
          <Step title="Ceritakan keluhannya">
            <fieldset data-error={errors.area ? '' : undefined}>
              <legend>Di bagian mana?</legend>
              <BodyMap
                value={draft.area}
                invalid={!!errors.area}
                onChange={(area) => change({ area })}
              />
              <Problem text={errors.area} />
            </fieldset>
            <fieldset data-error={errors.symptoms ? '' : undefined}>
              <legend>Apa yang kamu rasakan atau lihat?</legend>
              <p className="hint">Boleh pilih lebih dari satu.</p>
              <div className="options">
                {SYMPTOMS.map((s) => (
                  <label className="option" key={s.id}>
                    <input
                      type="checkbox"
                      checked={draft.symptoms.includes(s.id)}
                      onChange={() => change({ symptoms: toggle(draft.symptoms, s.id) })}
                    />
                    {s.label}
                  </label>
                ))}
              </div>
              <Problem text={errors.symptoms} />
            </fieldset>
            <fieldset data-error={errors.duration ? '' : undefined}>
              <legend>Sejak kapan?</legend>
              <div className="options">
                {DURATIONS.map((d) => (
                  <label className="option" key={d.id}>
                    <input
                      type="radio"
                      name="duration"
                      checked={draft.duration === d.id}
                      onChange={() => change({ duration: d.id })}
                    />
                    {d.label}
                  </label>
                ))}
              </div>
              <Problem text={errors.duration} />
            </fieldset>
            <LevelSlider
              id="severity"
              value={draft.severity}
              onChange={(severity) => change({ severity })}
            />
          </Step>
        )}

        {step === '3' && (
          <Step title="Tambahkan foto bila mau">
            <p className="lead">
              Saran tetap muncul tanpa foto. Dengan foto, kualitas gambarnya diperiksa dan, bila
              model riset aktif, polanya dibandingkan dengan dataset.
            </p>
            <div data-error={errors.photo ? '' : undefined}>
              <div
                className={`drop ${over ? 'over' : ''}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setOver(true);
                }}
                onDragLeave={() => setOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setOver(false);
                  choose(e.dataTransfer.files[0]);
                }}
              >
                <input
                  ref={picker}
                  id="photo"
                  className="sr-only"
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  aria-describedby="photo-help"
                  onChange={(e) => {
                    choose(e.target.files?.[0]);
                    e.target.value = '';
                  }}
                />
                {preview ? (
                  <>
                    <img src={preview} alt="Pratinjau foto yang kamu pilih" />
                    <div>
                      <ul className="quality" aria-label="Pemeriksaan foto" aria-live="polite">
                        {quality ? (
                          quality.map((q) => (
                            <li key={q.id} className={q.ok ? 'ok' : 'bad'}>
                              <strong>{q.label}</strong> {q.ok ? 'Baik' : q.fix}
                            </li>
                          ))
                        ) : (
                          <li>Memeriksa kualitas foto…</li>
                        )}
                      </ul>
                      <div className="actions">
                        <label className="button quiet" htmlFor="photo">
                          Ganti foto
                        </label>
                        <button
                          type="button"
                          className="icon-button"
                          aria-label="Hapus foto"
                          onClick={() => {
                            change({ file: null, consent: false });
                            picker.current?.focus();
                          }}
                        >
                          <Trash2 size={20} />
                        </button>
                      </div>
                    </div>
                  </>
                ) : (
                  <label className="drop-label" htmlFor="photo">
                    <ImagePlus size={34} strokeWidth={1.5} aria-hidden="true" />
                    <strong>Pilih atau letakkan foto</strong>
                    <span id="photo-help">
                      JPG, PNG, atau WebP, paling besar 10 MB. Ambil dari jarak sekitar 10 cm dengan
                      cahaya merata, tanpa filter, dan jangan sertakan seluruh wajah.
                    </span>
                  </label>
                )}
              </div>
              <Problem text={errors.photo} />
            </div>
            {draft.file && (
              <>
                <fieldset>
                  <legend>Diambil dengan apa?</legend>
                  <div className="options">
                    {(
                      [
                        ['clinical', 'Kamera biasa'],
                        ['dermoscopy', 'Dermatoskop'],
                      ] as const
                    ).map(([id, name]) => (
                      <label className="option" key={id}>
                        <input
                          type="radio"
                          name="kind"
                          checked={draft.imageKind === id}
                          onChange={() => change({ imageKind: id })}
                        />
                        {name}
                      </label>
                    ))}
                  </div>
                </fieldset>
                <div data-error={errors.consent ? '' : undefined}>
                  <label className="check">
                    <input
                      type="checkbox"
                      checked={draft.consent}
                      aria-invalid={!!errors.consent}
                      onChange={(e) => change({ consent: e.target.checked })}
                    />
                    <span>
                      Saya setuju foto ini dikirim ke server DermaScan untuk diperiksa. Foto tidak
                      disimpan, dan jawaban saya tidak ikut dikirim.{' '}
                      <Link to="/cara-kerja">Cara kerjanya</Link>
                    </span>
                  </label>
                  <Problem text={errors.consent} />
                </div>
              </>
            )}
          </Step>
        )}

        <div className="actions step-actions">
          <button className="button" type="submit">
            {step === '1'
              ? draft.danger.length
                ? 'Lihat langkah lengkap'
                : 'Lanjut ke keluhan'
              : step === '2'
                ? skipsPhoto
                  ? 'Lihat saran'
                  : 'Lanjut ke foto'
                : draft.file
                  ? 'Kirim foto dan lihat saran'
                  : 'Lihat saran tanpa foto'}
          </button>
          {step !== '1' && (
            <button type="button" className="button quiet" onClick={() => go(String(index))}>
              Kembali
            </button>
          )}
        </div>
      </form>

      <aside className="chart-card" aria-label="Ringkasan jawabanmu">
        <h2>Ringkasan</h2>
        <dl>
          <div>
            <dt>Tanda bahaya</dt>
            <dd>
              {draft.danger.length
                ? `${draft.danger.length} dipilih`
                : draft.noDanger
                  ? 'Tidak ada'
                  : 'Belum dijawab'}
            </dd>
          </div>
          <div>
            <dt>Bagian tubuh</dt>
            <dd>{areaLabel(draft.area)}</dd>
          </div>
          <div>
            <dt>Keluhan</dt>
            <dd>{describe({ ...draft, danger: [] }).join(', ') || 'Belum dipilih'}</dd>
          </div>
          <div>
            <dt>Sejak</dt>
            <dd>{durationLabel(draft.duration)}</dd>
          </div>
          <div>
            <dt>Foto</dt>
            <dd>{skipsPhoto ? 'Tidak diperlukan' : draft.file ? 'Sudah dipilih' : 'Tidak ada'}</dd>
          </div>
        </dl>
        <p>
          <Tick size={16} aria-hidden="true" /> Jawabanmu diproses di perangkat ini dan hilang saat
          halaman ditutup.
        </p>
      </aside>
    </div>
  );
}
function Step({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="step">
      <h1 id="step-title" tabIndex={-1}>
        {title}
      </h1>
      {children}
    </div>
  );
}
function Problem({ text }: { text?: string }) {
  return text ? (
    <p className="problem" role="alert">
      {text}
    </p>
  ) : null;
}

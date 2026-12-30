import { useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { Choice, Segments } from '../components/Controls';
import Icon from '../components/Icon';
import LevelChart from '../components/LevelChart';
import Skin from '../components/Skin';
import { Dialog, LevelSlider, Snackbar, levelWord } from '../components/ui';
import { emptyForm, useSession } from '../session';
import type { JournalForm } from '../session';
import { JOURNAL_KEY } from '../storage';
import type { JournalEntry } from '../storage';
import { AREAS } from '../triage';

const long = (d: string) =>
  new Date(d).toLocaleDateString('id-ID', { day: 'numeric', month: 'long', year: 'numeric' });
const severity = (e: JournalEntry) =>
  e.level === undefined ? e.feeling : `${e.level} dari 10, ${levelWord(e.level).toLowerCase()}`;

export default function Journal() {
  const { form, setForm, entries, setEntries, persistent, setPersistent } = useSession();
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [removing, setRemoving] = useState<JournalEntry | null>(null);
  const [turningOff, setTurningOff] = useState(false);
  const [chosen, setChosen] = useState('');
  const note = useRef<HTMLTextAreaElement>(null);
  const areas = [...new Set(entries.map((e) => e.area))];
  const area = areas.includes(chosen) ? chosen : (areas[0] ?? '');
  const edit = (patch: Partial<JournalForm>) => {
    setForm((f) => ({ ...f, ...patch }));
    setError('');
  };

  function commit(next: JournalEntry[]) {
    try {
      if (persistent) localStorage.setItem(JOURNAL_KEY, JSON.stringify(next));
      setEntries(next);
      return true;
    } catch {
      setError(
        'Penyimpanan browser penuh atau diblokir, jadi catatan belum berubah. Unduh jurnalmu, lalu matikan “Simpan di perangkat ini”.',
      );
      return false;
    }
  }
  function save(e: FormEvent) {
    e.preventDefault();
    if (!form.note.trim()) {
      setError('Tulis catatannya dulu sebelum menyimpan.');
      note.current?.focus();
      return;
    }
    const original = entries.find((n) => n.id === form.editing);
    if (form.editing && !original) {
      edit({ editing: null });
      setError('Catatan ini sudah dihapus di tab lain. Simpan lagi untuk membuatnya baru.');
      return;
    }
    if (!original && entries.length >= 100) {
      setError('Jurnal sudah berisi 100 catatan. Unduh, lalu hapus catatan lama.');
      return;
    }
    const entry: JournalEntry = {
      id: original?.id ?? crypto.randomUUID(),
      date: original?.date ?? new Date().toISOString(),
      area: form.area,
      level: form.level,
      note: form.note.trim(),
    };
    if (
      !commit(original ? entries.map((n) => (n.id === entry.id ? entry : n)) : [entry, ...entries])
    )
      return;
    setForm({ ...emptyForm, area: form.area, level: form.level });
    setChosen(form.area);
    setMessage(
      persistent
        ? 'Catatan tersimpan di perangkat ini.'
        : 'Catatan tersimpan sampai halaman ini ditutup.',
    );
  }
  function toggleStorage() {
    if (persistent) return setTurningOff(true);
    try {
      localStorage.setItem(JOURNAL_KEY, JSON.stringify(entries));
      setPersistent(true);
      setMessage('Jurnal sekarang tersimpan di perangkat ini.');
    } catch {
      setError('Browser ini memblokir penyimpanan. Catatan tetap ada sampai halaman ditutup.');
    }
  }
  function download() {
    const body = entries
      .map((n) => `${long(n.date)}\n${n.area}, ${severity(n)}\n${n.note}`)
      .join('\n\n');
    const url = URL.createObjectURL(
      new Blob([`Jurnal kulit DermaScan\nCatatan pribadi, bukan diagnosis.\n\n${body}\n`], {
        type: 'text/plain;charset=utf-8',
      }),
    );
    const a = document.createElement('a');
    a.href = url;
    a.download = 'jurnal-kulit.txt';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setMessage('Jurnal diunduh.');
  }

  return (
    <div className="container page">
      <div className="page-head">
        <h1>Jurnal kulit</h1>
        <p>Catat setiap beberapa hari agar kamu dan dokter bisa melihat arahnya.</p>
      </div>
      <div className="journal">
        <form noValidate onSubmit={save}>
          <h2>{form.editing ? 'Ubah catatan' : 'Catatan hari ini'}</h2>
          <div className="field">
            <label htmlFor="journal-area">Bagian tubuh</label>
            <select
              id="journal-area"
              value={form.area}
              onChange={(e) => edit({ area: e.target.value })}
            >
              {[...new Set([...AREAS.map((a) => a.label as string), form.area])].map((a) => (
                <option key={a}>{a}</option>
              ))}
            </select>
          </div>
          <LevelSlider
            id="journal-level"
            value={form.level}
            onChange={(level) => edit({ level })}
          />
          <div className="field">
            <label htmlFor="journal-note">Apa yang berubah?</label>
            <textarea
              ref={note}
              id="journal-note"
              rows={5}
              maxLength={2000}
              value={form.note}
              aria-invalid={!!error}
              aria-describedby="journal-error"
              placeholder="Contoh: pipi lebih kering sejak ganti sabun tiga hari lalu"
              onChange={(e) => edit({ note: e.target.value })}
            />
          </div>
          <p id="journal-error" className="problem" role={error ? 'alert' : undefined}>
            {error}
          </p>
          <div className="actions">
            <button type="submit" className="button">
              {form.editing ? 'Simpan perubahan' : 'Simpan catatan'}
            </button>
            {form.editing && (
              <button type="button" className="button text" onClick={() => setForm(emptyForm)}>
                Batal
              </button>
            )}
          </div>
          <Choice
            type="switch"
            className="setting storage"
            checked={persistent}
            onChange={toggleStorage}
          >
            <strong>Simpan di perangkat ini</strong>
            Tanpa ini, catatan hilang saat halaman ditutup. Siapa pun yang memakai browser ini bisa
            membacanya.
          </Choice>
        </form>

        <section className="entries" aria-labelledby="entries-title">
          <div className="row-head">
            <h2 id="entries-title">Riwayat</h2>
            {entries.length > 0 && (
              <div className="actions">
                <button type="button" className="button text" onClick={() => window.print()}>
                  <Icon name="print" size={20} />
                  Cetak untuk dokter
                </button>
                <button type="button" className="button text" onClick={download}>
                  <Icon name="download" size={20} />
                  Unduh
                </button>
              </div>
            )}
          </div>
          {areas.length > 1 && (
            <div role="group" aria-label="Grafik untuk bagian tubuh">
              <Segments>
                {areas.map((a) => (
                  <button
                    key={a}
                    type="button"
                    aria-pressed={a === area}
                    data-on={a === area || undefined}
                    onClick={() => setChosen(a)}
                  >
                    {a}
                  </button>
                ))}
              </Segments>
            </div>
          )}
          <LevelChart entries={entries} area={area} />
          {entries.length ? (
            <ol>
              {entries.map((n) => (
                <li key={n.id}>
                  <Skin kind={`level${n.level ?? 0}`} />
                  <div>
                    <div className="entry-head">
                      <time dateTime={n.date}>{long(n.date)}</time>
                      <span>
                        {n.area}, {severity(n)}
                      </span>
                    </div>
                    <p>{n.note}</p>
                    <div className="actions">
                      <button
                        type="button"
                        className="button text"
                        onClick={() => {
                          setForm({
                            note: n.note,
                            area: n.area,
                            level: n.level ?? 3,
                            editing: n.id,
                          });
                          note.current?.focus();
                        }}
                      >
                        Ubah
                      </button>
                      <button
                        type="button"
                        className="button text"
                        aria-label={`Hapus catatan ${long(n.date)}`}
                        onClick={() => setRemoving(n)}
                      >
                        Hapus
                      </button>
                    </div>
                  </div>
                </li>
              ))}
            </ol>
          ) : (
            <div className="empty">
              <Icon name="journal" size={40} />
              <h3>Belum ada catatan</h3>
              <p>
                Mulai dari keluhan hari ini. Setelah dua catatan untuk bagian tubuh yang sama,
                grafiknya muncul di sini.
              </p>
            </div>
          )}
        </section>
      </div>

      <Dialog
        open={!!removing}
        icon="trash"
        title="Hapus catatan ini?"
        onClose={() => setRemoving(null)}
      >
        <p>Catatan {removing && long(removing.date)} akan hilang dan tidak bisa dikembalikan.</p>
        <div className="actions">
          <button
            type="button"
            className="button text"
            data-autofocus
            onClick={() => setRemoving(null)}
          >
            Batal
          </button>
          <button
            type="button"
            className="button text danger"
            onClick={() => {
              if (commit(entries.filter((n) => n.id !== removing?.id))) {
                if (form.editing === removing?.id) setForm(emptyForm);
                setMessage('Catatan dihapus.');
              }
              setRemoving(null);
            }}
          >
            Hapus catatan
          </button>
        </div>
      </Dialog>
      <Dialog
        open={turningOff}
        icon="trash"
        title="Berhenti menyimpan di perangkat ini?"
        onClose={() => setTurningOff(false)}
      >
        <p>
          Salinan jurnal di browser akan dihapus. Catatan masih terlihat sampai halaman ini ditutup,
          jadi unduh dulu bila masih diperlukan.
        </p>
        <div className="actions">
          <button
            type="button"
            className="button text"
            data-autofocus
            onClick={() => setTurningOff(false)}
          >
            Batal
          </button>
          <button
            type="button"
            className="button text danger"
            onClick={() => {
              try {
                localStorage.removeItem(JOURNAL_KEY);
                setPersistent(false);
                setMessage('Salinan di perangkat ini dihapus.');
              } catch {
                setError('Browser menolak perubahan ini. Coba lagi.');
              }
              setTurningOff(false);
            }}
          >
            Hapus salinan
          </button>
        </div>
      </Dialog>
      <Snackbar message={message} onDone={() => setMessage('')} />
    </div>
  );
}

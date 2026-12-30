import { useEffect } from 'react';
import { Link, useLocation } from 'react-router-dom';
import report from '../../../content/model-report.json';

const { current, original } = report;
const NAMES: Record<string, string> = {
  akiec: 'Keratosis aktinik',
  bcc: 'Karsinoma sel basal',
  bkl: 'Keratosis jinak',
  df: 'Dermatofibroma',
  mel: 'Melanoma',
  nv: 'Tahi lalat biasa',
  vasc: 'Lesi pembuluh darah',
};
const percent = (n: number) => `${Math.round(n * 100)}%`;
const number = (n: number) => n.toLocaleString('id-ID');
const range = ([low, high]: number[]) => `${percent(low)} sampai ${percent(high)}`;

function Recall() {
  return (
    <div className="recall">
      <table>
        <caption>Hasil pada {number(current.test_images)} foto uji resmi</caption>
        <thead>
          <tr>
            <th scope="col">Label</th>
            <th scope="col">Dikenali dengan benar</th>
            <th scope="col">Rentang wajar</th>
            <th scope="col">Foto uji</th>
          </tr>
        </thead>
        <tbody>
          {[...current.classes]
            .sort((x, y) => y.recall - x.recall)
            .map((c) => (
              <tr key={c.code}>
                <th scope="row">{NAMES[c.code]}</th>
                <td>
                  <span className="bar" aria-hidden="true">
                    <i style={{ width: percent(c.recall) }} />
                  </span>
                  {percent(c.recall)}
                </td>
                <td>{range(c.ci95)}</td>
                <td>{number(c.test_images)}</td>
              </tr>
            ))}
        </tbody>
      </table>
    </div>
  );
}

/** A dot leaves the device and comes back. Only the photo crosses to the server. */
function Route({ trip }: { trip: boolean }) {
  return (
    <dd className="route" aria-hidden="true">
      <svg viewBox="0 0 280 120">
        <rect x="22" y="12" width="52" height="96" rx="12" />
        <path d="M42 98h12" />
        <rect x="190" y="30" width="68" height="26" rx="7" className={trip ? '' : 'off'} />
        <rect x="190" y="64" width="68" height="26" rx="7" className={trip ? '' : 'off'} />
        <path d="M201 43h.1M201 77h.1" className={trip ? 'dot' : 'dot off'} />
        <path
          className="path"
          d={trip ? 'M48 50C90 22 142 22 182 42M182 78C142 98 90 98 56 72' : 'M48 50h.1'}
        />
        <circle cx="48" cy="50" r="7" />
        {!trip && <path className="path" d="M36 72a16 16 0 0 0 24 0" />}
      </svg>
    </dd>
  );
}

export default function Method() {
  const { hash } = useLocation();
  useEffect(() => {
    if (hash) document.getElementById(hash.slice(1))?.scrollIntoView();
  }, [hash]);
  const { review } = current;
  return (
    <div className="container page method">
      <div className="page-head">
        <h1>Cara kerja DermaScan</h1>
        <p>
          DermaScan membantu menentukan langkah berikutnya. DermaScan tidak mendiagnosis, tidak
          meresepkan obat, dan tidak bisa menyatakan sebuah tahi lalat aman.
        </p>
      </div>
      <dl className="data-paths">
        <div>
          <dt>Jawabanmu</dt>
          <Route trip={false} />
          <dd>
            Diolah di perangkatmu dengan aturan tetap. Tanda bahaya selalu diperiksa lebih dulu.
            Tidak ada yang dikirim ke server.
          </dd>
        </div>
        <div>
          <dt>Fotomu</dt>
          <Route trip={true} />
          <dd>
            Diperiksa di perangkatmu. Foto baru dikirim bila model riset aktif, fotonya dari
            dermatoskop, dan kamu setuju. Setelah diproses di memori, foto dibuang. Hasilnya bisa
            menaikkan saran, tetapi tidak pernah menurunkannya.
          </dd>
        </div>
        <div>
          <dt>Jurnalmu</dt>
          <Route trip={false} />
          <dd>
            Hilang saat halaman ditutup, kecuali kamu memilih menyimpannya di browser. Salinan itu
            tidak dienkripsi dan tidak dicadangkan.
          </dd>
        </div>
      </dl>

      <section id="model" className="model">
        <h2>Seberapa jauh modelnya bisa dipercaya?</h2>
        <div className="prose">
          <p>
            Model risetnya adalah {current.architecture} yang mengenali tujuh jenis lesi pada foto
            dermatoskop. Model ini dilatih dengan dataset HAM10000 dan diuji sekali pada{' '}
            {number(current.test_images)} foto uji resmi, yang hampir semuanya dari lesi baru.
            Rata-rata {percent(current.balanced_accuracy.value)} foto tiap label dikenali dengan
            benar.
          </p>
          <p>
            <strong>
              Dari 100 melanoma, sekitar {Math.round(review.melanoma_sensitivity.value * 100)}{' '}
              ditandai untuk diperiksa dokter, dan sisanya terlewat.
            </strong>{' '}
            Sebagai gantinya, {percent(1 - review.specificity.value)} lesi jinak ikut ditandai.
            Karena masih ada yang terlewat, model ini mati secara bawaan, dan keluhan tahi lalat
            yang berubah selalu diarahkan ke dokter tanpa memakai foto.
          </p>
        </div>
        <Recall />
        <div className="prose">
          <h3>Versi pertama terlihat lebih bagus, tetapi angkanya keliru</h3>
          <p>
            Model lama mencatat akurasi {percent(original.accuracy)} untuk 16 label. Ternyata{' '}
            {percent(original.clinical_leak)} foto uji dari kamera biasa dan{' '}
            {percent(original.dermoscopy_leak)} foto uji dermatoskop punya kembaran di data latih,
            jadi model itu sebagian hanya mengingat. Model lama sudah dihapus. Model baru dilatih
            dengan semua foto dari satu lesi selalu berada di sisi yang sama.
          </p>
        </div>
      </section>
      <section className="prose">
        <h2>Yang belum dilakukan</h2>
        <p>
          Aturan saran dan isi panduan disusun dari sumber publik, dan belum ditinjau dokter. Foto
          latih berasal dari Austria dan Australia, jadi hasilnya pada kulit orang Indonesia belum
          diketahui. Foto telapak dan kuku juga hampir tidak ada, padahal melanoma pada orang Asia
          sering muncul di sana. Semua itu perlu diuji sebelum DermaScan dipakai sebagai layanan
          medis.
        </p>
        <div className="actions">
          <Link className="button" to="/periksa">
            Periksa keluhan
          </Link>
          <a href="https://github.com/gege010/DermaScan" target="_blank" rel="noreferrer">
            Lihat kode sumber
          </a>
        </div>
      </section>
    </div>
  );
}

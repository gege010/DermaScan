import { useEffect } from 'react';
import { Link, useLocation } from 'react-router-dom';
import report from '../../../content/model-report.json';

const NAMES: Record<string, string> = {
  acne: 'Jerawat',
  dry: 'Kulit kering',
  oily: 'Kulit berminyak',
  normal: 'Tanpa kelainan',
  combination: 'Kulit kombinasi',
  hyperpigmentation: 'Hiperpigmentasi',
  Nail_psoriasis: 'Psoriasis kuku',
  'SJS-TEN': 'Reaksi obat berat',
  Vitiligo: 'Vitiligo',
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

function Recall({ domain, title }: { domain: string; title: string }) {
  const rows = report.classes
    .filter((c) => c.domain === domain)
    .sort((a, b) => b.recall - a.recall);
  return (
    <div className="recall">
      <table>
        <caption>{title}</caption>
        <thead>
          <tr>
            <th scope="col">Label</th>
            <th scope="col">Dikenali dengan benar</th>
            <th scope="col">Foto asli</th>
            <th scope="col">Kembar di data latih</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((c) => (
            <tr key={c.code}>
              <th scope="row">{NAMES[c.code]}</th>
              <td>
                <span className="bar" aria-hidden="true">
                  <i style={{ width: percent(c.recall) }} />
                </span>
                {percent(c.recall)}
              </td>
              <td>{number(c.originals)}</td>
              <td>{percent(c.leaked / c.test_images)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Left of the dashed line is the device, right of it the server. */
function Route({ trip }: { trip: boolean }) {
  return (
    <dd className="route" aria-hidden="true">
      <svg viewBox="0 0 320 92">
        <path d="M200 6v64" className="border" />
        <text x="0" y="88">
          Perangkatmu
        </text>
        <text x="320" y="88" textAnchor="end">
          Server
        </text>
        <path
          d={
            trip
              ? 'M26 38C90 8 190 4 262 20c30 7 26 32-4 34C190 60 110 60 46 46m12-9-13 9 14 8'
              : 'M26 38C62 6 142 4 156 26s-34 38-110 21m13-10-14 10 14 8'
          }
        />
        <circle cx="20" cy="42" r="8" />
      </svg>
    </dd>
  );
}

export default function Method() {
  const { hash } = useLocation();
  useEffect(() => {
    if (hash) document.getElementById(hash.slice(1))?.scrollIntoView();
  }, [hash]);
  const acne = report.classes.find((c) => c.code === 'acne')!;
  const melanoma = report.classes.find((c) => c.code === 'mel')!;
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
            Dikirim hanya setelah kamu setuju, diproses di memori, lalu dibuang. Tidak diteruskan ke
            layanan AI lain. Hasil foto bisa menaikkan saran, tetapi tidak pernah menurunkannya.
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
            Model risetnya adalah {report.architecture} yang dilatih pada 16 label. Laporan awalnya
            mencatat akurasi {percent(report.accuracy)} dari {number(report.test_images)} foto uji.
            Angka itu terlalu bagus, dan inilah sebabnya.
          </p>
          <p>
            <strong>
              {percent(report.clinical_leak)} foto uji dari kamera biasa punya kembaran di data
              latih.
            </strong>{' '}
            Dataset aslinya sudah berisi salinan yang dipotong, dibalik, atau diubah warnanya
            sebelum dibagi. Label jerawat, misalnya, terdiri dari {number(acne.files)} file, tetapi
            hanya {acne.originals} foto asli. Untuk foto dermatoskop,{' '}
            {percent(report.dermoscopy_leak)} foto uji berasal dari lesi yang juga ada di data
            latih.
          </p>
          <p>
            <strong>
              Bahkan dengan bantuan itu, model hanya mengenali {percent(melanoma.recall)} melanoma.
            </strong>{' '}
            Karena itu model ini mati secara bawaan, dan keluhan tahi lalat yang berubah selalu
            diarahkan ke dokter tanpa memakai foto.
          </p>
        </div>
        <Recall domain="dermoscopy" title="Foto dermatoskop" />
        <Recall domain="clinical" title="Foto kamera biasa" />
        <p className="hint">
          Makin tinggi kolom “Kembar di data latih”, makin tidak bisa dipercaya persentase di
          sebelahnya.
        </p>
      </section>
      <section className="prose">
        <h2>Yang belum dilakukan</h2>
        <p>
          Aturan saran dan isi panduan disusun dari sumber publik, dan belum ditinjau dokter. Model
          belum diuji pada pasien nyata, pada beragam warna kulit, atau pada beragam kamera. Semua
          itu wajib dilakukan sebelum DermaScan dipakai sebagai layanan medis.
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

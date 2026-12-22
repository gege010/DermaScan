import { Link } from 'react-router-dom';
import Layers from '../components/Layers';
import LevelChart from '../components/LevelChart';
import SkinHero from '../components/SkinHero';
import SkinPatch from '../components/SkinPatch';
import { guides } from '../guides';
import { SYMPTOMS } from '../triage';

const SAMPLE = [7, 7, 6, 6, 4, 5, 3, 2].map((level, i) => ({
  id: String(i),
  date: new Date(2026, 2, 2 + i * 2).toISOString(),
  area: 'Tangan',
  note: '',
  level,
}));

export default function Home() {
  return (
    <>
      <SkinHero>
        <h1>Ada yang berubah di kulitmu?</h1>
        <p>
          Ceritakan keluhanmu, tambahkan foto bila mau, lalu ketahui apa yang bisa dilakukan di
          rumah dan kapan harus ke dokter.
        </p>
        <div className="actions">
          <Link className="button on-skin" to="/periksa">
            Periksa keluhan
          </Link>
          <Link className="text-link" to="/contoh">
            Lihat contoh hasil
          </Link>
        </div>
      </SkinHero>
      <section className="container complaints" aria-labelledby="complaints-title">
        <h2 id="complaints-title">Apa yang sedang kamu alami?</h2>
        <ul>
          {SYMPTOMS.map((s) => (
            <li key={s.id}>
              <Link to={`/periksa?gejala=${s.id}`}>{s.label}</Link>
            </li>
          ))}
        </ul>
        <p className="emergency-line">
          Sulit bernapas, atau kulit melepuh disertai demam? <a href="tel:119">Telepon 119</a> atau
          langsung ke IGD.
        </p>
      </section>
      <Layers />
      <section className="container journal-teaser">
        <div>
          <h2>Satu foto jarang cukup. Catatan dua minggu jauh lebih membantu.</h2>
          <p>
            Tulis keluhan dan seberapa mengganggu rasanya. Jurnal menyusunnya menjadi grafik dan
            ringkasan yang bisa kamu cetak untuk dokter. Tidak perlu akun.
          </p>
          <Link className="button" to="/jurnal">
            Buka jurnal
          </Link>
        </div>
        <div>
          <LevelChart entries={SAMPLE} area="Tangan" />
          <p className="hint">Contoh dari data rekaan.</p>
        </div>
      </section>
      <section className="container" aria-labelledby="guides-title">
        <div className="row-head">
          <h2 id="guides-title">Panduan yang bisa kamu cek sumbernya</h2>
          <Link to="/panduan">Semua {guides.length} panduan</Link>
        </div>
        <ul className="guide-grid">
          {['itchy-skin', 'dark-marks', 'ringworm', 'changing-skin'].map((id) => {
            const g = guides.find((x) => x.id === id)!;
            return (
              <li key={id}>
                <Link to={`/panduan/${id}`}>
                  <SkinPatch kind={g.skin} />
                  <h3>{g.title}</h3>
                  <p>{g.excerpt}</p>
                </Link>
              </li>
            );
          })}
        </ul>
      </section>
    </>
  );
}

import { Link } from 'react-router-dom';
import { Loop } from '../components/Ink';
import Layers from '../components/Layers';
import LevelChart from '../components/LevelChart';
import SkinHero from '../components/SkinHero';
import SkinSlab from '../components/SkinSlab';
import { SymptomLinks } from '../components/Symptoms';
import { guides } from '../guides';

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
        <SymptomLinks />
        <p className="emergency-line">
          Sulit bernapas, atau kulit melepuh disertai demam?{' '}
          <a href="tel:119">
            Telepon 119
            <Loop />
          </a>{' '}
          atau langsung ke IGD.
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
        <div className="guide-feature">
          <SkinSlab calm="left" features={[{ x: 0.76, y: 0.5, r: 62, type: 'mole' }]}>
            <Link to="/panduan/changing-skin">
              <h2 id="guides-title">Tahi lalat mana yang perlu diperiksa?</h2>
              <span>Baca panduannya</span>
            </Link>
          </SkinSlab>
          <div>
            <p>Setiap panduan diringkas dari sumber medis publik, dan tautan aslinya selalu ada.</p>
            <ul>
              {['itchy-skin', 'dark-marks', 'ringworm', 'contact-dermatitis'].map((id) => {
                const g = guides.find((x) => x.id === id)!;
                return (
                  <li key={id}>
                    <Link to={`/panduan/${id}`}>{g.title}</Link>
                  </li>
                );
              })}
            </ul>
            <Link className="button quiet" to="/panduan">
              Semua {guides.length} panduan
            </Link>
          </div>
        </div>
      </section>
    </>
  );
}

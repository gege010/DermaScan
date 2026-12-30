import { Link } from 'react-router-dom';
import Icon from '../components/Icon';
import Layers from '../components/Layers';
import LevelChart from '../components/LevelChart';
import Skin from '../components/Skin';
import SkinHero from '../components/SkinHero';
import { SymptomLinks } from '../components/Symptoms';
import { guides } from '../guides';

const SAMPLE = [7, 7, 6, 6, 4, 5, 3, 2].map((level, i) => ({
  id: String(i),
  date: new Date(2026, 2, 2 + i * 2).toISOString(),
  area: 'Tangan',
  note: '',
  level,
}));

const FEATURED = [
  { id: 'changing-skin', text: 'Tahi lalat mana yang perlu diperiksa?' },
  { id: 'dark-marks', text: 'Bercak gelap setelah luka atau jerawat' },
  { id: 'ringworm', text: 'Ruam yang sering berbentuk cincin' },
];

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
          <Link className="button large" to="/periksa">
            Periksa keluhan
          </Link>
          <Link className="button text large" to="/contoh">
            Lihat contoh hasil
          </Link>
        </div>
      </SkinHero>
      <section className="container complaints" aria-labelledby="complaints-title">
        <h2 id="complaints-title">Apa yang sedang kamu alami?</h2>
        <SymptomLinks />
        <p className="emergency-line">
          <Icon name="emergency" />
          <span>
            Sulit bernapas, atau kulit melepuh disertai demam? <a href="tel:119">Telepon 119</a>{' '}
            atau langsung ke IGD.
          </span>
        </p>
      </section>
      <Layers />
      <section className="container journal-teaser">
        <div className="panel">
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
        </div>
      </section>
      <section className="container guides" aria-labelledby="guides-title">
        <div className="page-head">
          <h2 id="guides-title">Pahami kulitmu lebih dalam</h2>
          <p>Diringkas dari sumber medis publik, dan tautan aslinya selalu ada.</p>
        </div>
        <ul className="tiles">
          {FEATURED.map(({ id, text }) => {
            const g = guides.find((x) => x.id === id)!;
            return (
              <li key={id}>
                <Link to={`/panduan/${id}`}>
                  <h3>{text}</h3>
                  <Skin kind={g.skin} />
                </Link>
              </li>
            );
          })}
        </ul>
        <div className="actions">
          <Link className="button tonal" to="/panduan">
            Lihat semua {guides.length} panduan
          </Link>
        </div>
      </section>
    </>
  );
}

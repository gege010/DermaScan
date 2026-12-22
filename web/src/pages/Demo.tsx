import { Link } from 'react-router-dom';

const example = {
  symptoms: 'Kulit pipi terasa kering dan gatal sejak dua hari lalu setelah mencoba sabun baru.',
  steps: [
    'Catat kapan keluhan muncul dan produk yang baru digunakan.',
    'Amati apakah keluhan berkurang, menetap, atau memburuk.',
    'Jika keluhan menetap atau memburuk, periksakan ke dokter.',
  ],
};

export default function Demo() {
  return (
    <div className="container page scan-page">
      <div className="page-intro">
        <h1>Hasil simulasi</h1>
        <p>
          Kasus fiktif untuk edukasi. Ini bukan diagnosis. Tidak ada foto atau data pribadi yang
          dikirim.
        </p>
      </div>
      <section className="analysis-result" aria-label="Contoh hasil analisis">
        <p className="eyebrow">SIMULASI · KELUHAN CONTOH</p>
        <div className="result-summary">
          <h2>Kulit kering dan gatal</h2>
          <p>{example.symptoms}</p>
        </div>
        <div className="result-grid">
          <div>
            <h3>Yang bisa kamu lakukan</h3>
            <ol className="next-steps">
              {example.steps.map((step) => (
                <li key={step}>{step}</li>
              ))}
            </ol>
          </div>
          <div className="result-evidence">
            <h3>Di balik hasil ini</h3>
            <p>
              Contoh ini sudah disiapkan sebelumnya. Penyebab keluhan belum diketahui. Tidak ada
              pemeriksaan foto atau prediksi model.
            </p>
            <Link className="source-link" to="/panduan">
              Baca panduan perawatan kulit
            </Link>
          </div>
        </div>
        <div className="result-actions">
          <Link className="button primary" to="/analisis">
            Mulai analisis sendiri
          </Link>
          <Link className="quiet-link" to="/">
            Kembali ke beranda
          </Link>
        </div>
      </section>
    </div>
  );
}

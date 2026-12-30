import { Link, useLocation, useParams, useSearchParams } from 'react-router-dom';
import Icon from '../components/Icon';
import Skin from '../components/Skin';
import { guides } from '../guides';

const ALL = 'Semua';
const text = (g: (typeof guides)[number]) =>
  `${g.title} ${g.excerpt} ${g.sections.map((s) => `${s.title} ${s.body}`).join(' ')}`.toLocaleLowerCase(
    'id-ID',
  );

export default function Learn() {
  const [params, setParams] = useSearchParams();
  const query = params.get('q') ?? '';
  const category = params.get('kategori') ?? ALL;
  const words = query.toLocaleLowerCase('id-ID').split(/\s+/).filter(Boolean);
  const found = guides.filter(
    (g) =>
      (category === ALL || g.category === category) &&
      words.every((word) => text(g).includes(word)),
  );
  function update(key: string, value: string) {
    const next = new URLSearchParams(params);
    if (value && value !== ALL) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: true });
  }
  return (
    <div className="container page">
      <div className="page-head">
        <h1>Panduan kulit</h1>
        <p>
          Ringkasan singkat dari NHS, American Academy of Dermatology, dan DermNet. Belum ditinjau
          dokter, jadi sumber aslinya selalu disertakan.
        </p>
      </div>
      <div className="library-tools">
        <div className="search">
          <Icon name="search" />
          <label className="sr-only" htmlFor="search">
            Cari panduan
          </label>
          <input
            id="search"
            type="search"
            value={query}
            placeholder="Cari gejala atau kondisi"
            onChange={(e) => update('q', e.target.value)}
          />
          {query && (
            <button
              type="button"
              className="icon-button"
              aria-label="Hapus pencarian"
              onClick={() => {
                update('q', '');
                document.getElementById('search')?.focus();
              }}
            >
              <Icon name="close" />
            </button>
          )}
        </div>
        <div className="chips" role="group" aria-label="Kategori">
          {[ALL, ...new Set(guides.map((g) => g.category))].map((c) => (
            <button
              key={c}
              type="button"
              className="chip"
              aria-pressed={c === category}
              onClick={() => update('kategori', c)}
            >
              {c === category && <Icon name="check" size={18} />}
              {c}
            </button>
          ))}
        </div>
      </div>
      <p className="count" role="status">
        {found.length} panduan
      </p>
      {found.length ? (
        [...new Set(found.map((g) => g.category))].map((c) => (
          <section className="shelf" key={c}>
            <h2>{c}</h2>
            <ul className="guide-grid">
              {found
                .filter((g) => g.category === c)
                .map((g) => (
                  <li key={g.id}>
                    <Link to={`/panduan/${g.id}`} state={{ search: params.toString() }}>
                      <Skin kind={g.skin} />
                      <h3>{g.title}</h3>
                      <p>{g.excerpt}</p>
                    </Link>
                  </li>
                ))}
            </ul>
          </section>
        ))
      ) : (
        <div className="empty">
          <h2>Tidak ada panduan yang cocok</h2>
          <p>Coba kata yang lebih umum, misalnya “gatal” atau “bercak”.</p>
          <button type="button" className="button tonal" onClick={() => setParams({})}>
            Tampilkan semua panduan
          </button>
        </div>
      )}
    </div>
  );
}

export function Article() {
  const { id } = useParams();
  const search: string | undefined = useLocation().state?.search;
  const guide = guides.find((g) => g.id === id);
  if (!guide)
    return (
      <div className="container page empty">
        <h1>Panduan ini tidak ditemukan</h1>
        <Link className="button" to="/panduan">
          Lihat semua panduan
        </Link>
      </div>
    );
  const others = guides
    .filter((g) => g.category === guide.category && g.id !== guide.id)
    .slice(0, 3);
  const urgent = guide.id === 'serious-rash';
  return (
    <article className="container page article">
      <header>
        <div>
          <Link className="back" to={{ pathname: '/panduan', search }}>
            <Icon name="back" size={20} />
            Semua panduan
          </Link>
          <h1>{guide.title}</h1>
          <p>{guide.excerpt}</p>
        </div>
        <Skin kind={guide.skin} />
      </header>
      <div className="article-body">
        <div>
          {guide.sections.map((s) =>
            s.title === 'Kapan ke dokter' || s.title.startsWith('Pergi') ? (
              <section
                className={s.title.startsWith('Pergi') ? 'when urgent' : 'when'}
                key={s.title}
              >
                <h2>
                  <Icon name={s.title.startsWith('Pergi') ? 'emergency' : 'periksaOn'} />
                  {s.title}
                </h2>
                <p>{s.body}</p>
              </section>
            ) : (
              <section key={s.title}>
                <h2>{s.title}</h2>
                <p>{s.body}</p>
              </section>
            ),
          )}
          <p className="source">
            Diringkas dari{' '}
            <a href={guide.source.url} target="_blank" rel="noreferrer">
              {guide.source.title}
            </a>
            . Gambar di halaman ini ilustrasi buatan, bukan foto pasien.
          </p>
        </div>
        <aside>
          {urgent ? (
            <a className="button call" href="tel:119">
              <Icon name="call" />
              Telepon 119
            </a>
          ) : (
            <Link
              className="button"
              to={guide.symptoms[0] ? `/periksa?gejala=${guide.symptoms[0]}` : '/periksa'}
            >
              Periksa keluhan ini
            </Link>
          )}
          {others.length > 0 && (
            <>
              <h2>Baca juga</h2>
              <ul>
                {others.map((g) => (
                  <li key={g.id}>
                    <Link to={`/panduan/${g.id}`}>{g.title}</Link>
                  </li>
                ))}
              </ul>
            </>
          )}
        </aside>
      </div>
    </article>
  );
}

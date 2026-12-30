import { useEffect, useRef } from 'react';
import { Link, NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { Brand, Mark } from './components/Brand';
import Icon from './components/Icon';
import { SessionProvider } from './session';
import Check from './pages/Check';
import Example from './pages/Example';
import Home from './pages/Home';
import Journal from './pages/Journal';
import Learn, { Article } from './pages/Learn';
import Method from './pages/Method';

const LINKS = [
  { to: '/periksa', label: 'Periksa', icon: 'periksa' },
  { to: '/panduan', label: 'Panduan', icon: 'panduan' },
  { to: '/jurnal', label: 'Jurnal', icon: 'jurnal' },
  { to: '/cara-kerja', label: 'Cara kerja', icon: 'cara' },
] as const;

function Shell() {
  const { pathname, hash } = useLocation();
  const first = useRef(true);
  useEffect(() => {
    const page =
      pathname === '/contoh' ? 'Contoh hasil' : LINKS.find((l) => pathname.startsWith(l.to))?.label;
    document.title = page ? `${page} | DermaScan` : 'DermaScan: kenali keluhan kulitmu';
    if (first.current) {
      first.current = false;
      return;
    }
    if (!hash) window.scrollTo({ top: 0, behavior: 'instant' });
    document.getElementById('main')?.focus({ preventScroll: true });
  }, [pathname, hash]);
  return (
    <>
      <a className="skip-link" href="#main">
        Lewati ke konten
      </a>
      <header className="site-header">
        <Brand />
        <nav aria-label="Navigasi utama">
          {LINKS.map(({ to, label, icon }) => (
            <NavLink key={to} to={to}>
              {({ isActive }) => (
                <>
                  <span className="indicator">
                    <Icon name={isActive ? `${icon}On` : icon} />
                  </span>
                  <span>{label}</span>
                </>
              )}
            </NavLink>
          ))}
        </nav>
        <a className="sos" href="tel:119" aria-label="Darurat 119, telepon sekarang">
          <Icon name="emergency" />
          <span>
            <span className="sos-word">Darurat </span>119
          </span>
        </a>
      </header>
      <main id="main" tabIndex={-1}>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/periksa" element={<Check />} />
          <Route path="/contoh" element={<Example />} />
          <Route path="/panduan" element={<Learn />} />
          <Route path="/panduan/:id" element={<Article />} />
          <Route path="/jurnal" element={<Journal />} />
          <Route path="/cara-kerja" element={<Method />} />
          <Route path="/analisis" element={<Navigate to="/periksa" replace />} />
          <Route path="/demo" element={<Navigate to="/contoh" replace />} />
          <Route path="/pendekatan" element={<Navigate to="/cara-kerja" replace />} />
          <Route
            path="*"
            element={
              <div className="container page empty">
                <h1>Halaman ini tidak ada</h1>
                <Link className="button" to="/">
                  Ke beranda
                </Link>
              </div>
            }
          />
        </Routes>
      </main>
      <footer className="site-footer">
        <Mark spot={false} />
        <p className="footer-line">Kalau ragu, temui dokter.</p>
        <div>
          <p>
            DermaScan memberi informasi umum untuk orang dewasa dan tidak menggantikan pemeriksaan
            dokter.
          </p>
          <p>
            Keadaan darurat: <a href="tel:119">119</a>
          </p>
          <Link to="/cara-kerja">Privasi dan batas kemampuan</Link>
        </div>
      </footer>
    </>
  );
}
export default function App() {
  return (
    <SessionProvider>
      <Shell />
    </SessionProvider>
  );
}

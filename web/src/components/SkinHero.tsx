import { useCallback, useEffect, useRef, useState } from 'react';
import type { KeyboardEvent, PointerEvent, ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { useSession } from '../session';
import { drawSkin, onSkinReady } from '../skin/renderer';
import type { Feature } from '../skin/renderer';
import { TONES } from '../skin/tones';
import { Ring } from './Ink';

type Point = { x: number; y: number };
const SPOTS = [
  {
    name: 'Tahi lalat',
    type: 'mole',
    wide: [0.79, 0.3],
    tall: [0.64, 0.56],
    r: 21,
    text: 'Lewat lensa, pigmennya membentuk jaring. Periksakan bila ukuran, bentuk, atau warnanya berubah.',
    to: '/panduan/changing-skin',
  },
  {
    name: 'Jerawat',
    type: 'papule',
    wide: [0.92, 0.6],
    tall: [0.88, 0.71],
    r: 12,
    text: 'Pori yang tersumbat dan meradang. Jangan dipencet, karena bisa berbekas.',
    to: '/panduan/acne',
  },
  {
    name: 'Kulit kering',
    type: 'dry',
    wide: [0.6, 0.68],
    tall: [0.19, 0.68],
    r: 50,
    text: 'Alur kulit melebar dan sisiknya terangkat. Pelembap membantu menahan air.',
    to: '/panduan/dry-skin',
  },
] as const;

export default function SkinHero({ children }: { children: ReactNode }) {
  const { tone, setTone } = useSession();
  const root = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const frame = useRef(0);
  const dragging = useRef(false);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [lens, setLens] = useState<Point | null>(null);

  const wide = size.w >= 860;
  const radius = wide ? Math.min(172, size.h * 0.25) : Math.min(104, size.w * 0.27);
  const spots = SPOTS.map((s) => {
    const [x, y] = wide ? s.wide : s.tall;
    return { ...s, x: x * size.w, y: y * size.h, r: wide ? s.r : s.r * 0.72 };
  });
  const position = lens ?? { x: spots[0].x, y: spots[0].y };
  const near = spots.reduce((a, b) =>
    Math.hypot(a.x - position.x, a.y - position.y) < Math.hypot(b.x - position.x, b.y - position.y)
      ? a
      : b,
  );
  const active =
    Math.hypot(near.x - position.x, near.y - position.y) < radius * 0.6 ? near.name : null;

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const { width: w, height: h } = entry.contentRect;
      setSize((old) => {
        if (old.w && Math.abs(old.w - w) > 1) setLens(null);
        return { w, h };
      });
    });
    observer.observe(root.current!);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    if (!size.w || !canvas.current) return;
    const draw = () => {
      const marks: Feature[] = spots.map((s) => ({ x: s.x, y: s.y, r: s.r, type: s.type }));
      drawSkin(canvas.current!, tone.hex, {
        scale: wide ? 15 : 12,
        calm: wide ? 'left' : 'ends',
        features: marks,
        lens: { ...position, r: radius, zoom: 3 },
      });
    };
    let id = requestAnimationFrame(draw);
    const forget = onSkinReady(() => (id = requestAnimationFrame(draw)));
    return () => {
      cancelAnimationFrame(id);
      forget();
    };
    // `spots`, `radius` and `wide` follow from `size`.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [size, position.x, position.y, tone]);
  useEffect(() => () => cancelAnimationFrame(frame.current), []);

  const clamp = useCallback(
    (p: Point) => ({
      x: Math.min(size.w - radius * 0.5, Math.max(radius * 0.5, p.x)),
      y: Math.min(size.h - radius * 0.5, Math.max(radius * 0.5, p.y)),
    }),
    [size, radius],
  );
  function glide(to: Point) {
    cancelAnimationFrame(frame.current);
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return setLens(to);
    const from = position;
    const start = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, (now - start) / 420);
      const k = 1 - (1 - t) ** 4;
      setLens({ x: from.x + (to.x - from.x) * k, y: from.y + (to.y - from.y) * k });
      if (t < 1) frame.current = requestAnimationFrame(step);
    };
    frame.current = requestAnimationFrame(step);
  }
  function drag(e: PointerEvent) {
    if (!dragging.current) return;
    const box = root.current!.getBoundingClientRect();
    setLens(clamp({ x: e.clientX - box.left, y: e.clientY - box.top }));
  }
  function nudge(e: KeyboardEvent) {
    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[
      e.key
    ];
    if (!move) return;
    e.preventDefault();
    setLens(clamp({ x: position.x + move[0] * 24, y: position.y + move[1] * 24 }));
  }
  const spot = active ? near : null;

  return (
    <section className="hero" ref={root}>
      <canvas ref={canvas} className="hero-skin" aria-hidden="true" />
      <div className="hero-copy">{children}</div>
      {!!size.w && (
        <>
          {spots.map((s) => (
            <button
              key={s.name}
              type="button"
              className={`spot ${active === s.name ? 'under-lens' : ''}`}
              style={{ left: s.x, top: s.y, width: s.r * 3.1, height: s.r * 3.1 }}
              aria-pressed={active === s.name}
              onClick={() => glide({ x: s.x, y: s.y })}
            >
              <Ring size={s.r * 3.1} />
              <span>{s.name}</span>
            </button>
          ))}
          <button
            type="button"
            className="lens"
            style={{ left: position.x, top: position.y, width: radius * 2, height: radius * 2 }}
            aria-label="Lensa pembesar. Geser, atau gunakan tombol panah."
            onPointerDown={(e) => {
              cancelAnimationFrame(frame.current);
              dragging.current = true;
              e.currentTarget.setPointerCapture(e.pointerId);
            }}
            onPointerMove={drag}
            onPointerUp={() => (dragging.current = false)}
            onPointerCancel={() => (dragging.current = false)}
            onKeyDown={nudge}
          >
            <svg viewBox="0 0 200 200" aria-hidden="true">
              <circle cx="100" cy="100" r="97" className="lens-rim" />
              {[...Array(13)].map((_, i) => (
                <path key={i} d={`M${64 + i * 6} 181v${i % 3 ? 4 : 8}`} className="lens-tick" />
              ))}
            </svg>
          </button>
        </>
      )}
      <div className="hero-foot">
        <p className="lens-note" role="status">
          {spot ? (
            <>
              <strong>{spot.name}.</strong> {spot.text} <Link to={spot.to}>Baca panduannya</Link>
            </>
          ) : (
            <>
              <strong>Alur kulit.</strong> Pola garis halus ini berbeda di tiap bagian tubuh. Geser
              lensa ke area yang dilingkari.
            </>
          )}
        </p>
        <fieldset className="tones">
          <legend>Warna kulit</legend>
          {TONES.map((t) => (
            <label key={t.name} title={t.name} style={{ color: t.hex }}>
              <input
                type="radio"
                name="tone"
                aria-label={t.name}
                checked={tone.name === t.name}
                onChange={() => setTone(t)}
              />
              {tone.name === t.name && <Ring size={42} />}
            </label>
          ))}
        </fieldset>
      </div>
    </section>
  );
}

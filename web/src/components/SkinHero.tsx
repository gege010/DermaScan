import { useCallback, useEffect, useRef, useState } from 'react';
import type { CSSProperties, KeyboardEvent, PointerEvent, ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { useSession } from '../session';
import { drawSkin, onSkinReady } from '../skin/renderer';
import type { Feature } from '../skin/renderer';
import { TONES } from '../skin/tones';

type Point = { x: number; y: number };
const SPOTS = [
  {
    name: 'Tahi lalat',
    type: 'mole',
    at: [0.53, 0.37],
    r: 20,
    text: 'Lewat lensa, pigmennya membentuk jaring. Periksakan bila ukuran, bentuk, atau warnanya berubah.',
    to: '/panduan/changing-skin',
  },
  {
    name: 'Jerawat',
    type: 'papule',
    at: [0.7, 0.66],
    r: 13,
    text: 'Pori yang tersumbat dan meradang. Jangan dipencet, karena bisa berbekas.',
    to: '/panduan/acne',
  },
  {
    name: 'Kulit kering',
    type: 'dry',
    at: [0.24, 0.74],
    r: 38,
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

  const wide = size.w >= 420;
  const radius = Math.min(124, size.w * 0.25);
  // The surface is a very large globe, so the light falls off gently towards the edges.
  const globe = {
    x: size.w * 0.45,
    y: size.h * 0.52,
    r: Math.max(1, Math.hypot(size.w, size.h) * 0.78),
  };
  const spots = SPOTS.map((s) => ({
    ...s,
    x: s.at[0] * size.w,
    y: s.at[1] * size.h,
    r: wide ? s.r : s.r * 0.76,
  }));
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
        scale: wide ? 8 : 6.5,
        globe,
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
    // `spots`, `globe`, `radius` and `wide` follow from `size`.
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
    <section className="hero">
      <div className="hero-copy">{children}</div>
      <div className="shell">
        <div className="stage" ref={root}>
          <canvas ref={canvas} aria-hidden="true" />
          {!!size.w && (
            <>
              {spots.map((s) => (
                <button
                  key={s.name}
                  type="button"
                  className={`spot ${active === s.name ? 'under-lens' : ''}`}
                  style={{ left: s.x, top: s.y, width: s.r * 2.9, height: s.r * 2.9 }}
                  aria-pressed={active === s.name}
                  onClick={() => glide({ x: s.x, y: s.y })}
                >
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
                  {[...Array(72)].map((_, i) => (
                    <path
                      key={i}
                      d={`M100 ${i % 6 ? 3.6 : 4.6}v${i % 6 ? 2 : 4}`}
                      transform={`rotate(${i * 5} 100 100)`}
                    />
                  ))}
                </svg>
              </button>
            </>
          )}
        </div>
      </div>
      <div className="hero-foot">
        <fieldset className="tones">
          <legend className="sr-only">Warna kulit</legend>
          {TONES.map((t) => (
            <label key={t.name} style={{ '--tone': t.hex } as CSSProperties}>
              <input
                type="radio"
                name="tone"
                aria-label={t.name}
                checked={tone.name === t.name}
                onChange={() => setTone(t)}
              />
            </label>
          ))}
        </fieldset>
        <p className="tone-name" aria-hidden="true">
          Warna kulit: {tone.name.toLowerCase()}
        </p>
        <p className="lens-note" role="status">
          {spot ? (
            <>
              <strong>{spot.name}.</strong> {spot.text} <Link to={spot.to}>Baca panduannya</Link>
            </>
          ) : (
            <>
              <strong>Alur kulit.</strong> Pola garis halus ini berbeda di tiap bagian tubuh. Geser
              lensa ke titik yang ditandai.
            </>
          )}
        </p>
      </div>
    </section>
  );
}

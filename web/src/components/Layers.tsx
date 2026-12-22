import { useState } from 'react';
import { Link } from 'react-router-dom';
import { Segments } from './Controls';

const LAYERS = [
  {
    name: 'Epidermis',
    text: 'Pelindung terluar, tempat pigmen dibuat. Kulit kering, bercak warna, dan tahi lalat yang umum berawal di sini.',
    links: [
      ['Kulit kering', 'dry-skin'],
      ['Bercak gelap', 'dark-marks'],
      ['Tahi lalat', 'changing-skin'],
    ],
  },
  {
    name: 'Dermis',
    text: 'Berisi pembuluh darah, saraf, folikel rambut, dan kelenjar minyak. Jerawat terbentuk di folikelnya. Rasa gatal dan nyeri ditangkap saraf di sini dan di epidermis.',
    links: [
      ['Jerawat', 'acne'],
      ['Kulit gatal', 'itchy-skin'],
    ],
  },
  {
    name: 'Subkutis',
    text: 'Lapisan lemak yang menahan benturan dan menjaga suhu tubuh. Infeksi yang mencapai lapisan ini membuat kulit bengkak, panas, dan nyeri.',
    links: [['Tanda bahaya', 'serious-rash']],
  },
] as const;

/** A cross-section built once from a fixed seed, so it looks the same on every visit. */
const W = 1100;
const H = 470;
const FOLLICLES = [175, 560, 925];
const PLATE = (() => {
  let seed = 7;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const n = (v: number) => v.toFixed(1);
  const top = (x: number) => 64 + 3 * Math.sin(x / 90);
  const base = (x: number) => 142 + 13 * Math.sin(x / 19) + 4 * Math.sin(x / 47);
  const floor = (x: number) => 322 + 10 * Math.sin(x / 110) + 4 * Math.sin(x / 43);
  const curve = (f: (x: number) => number) => {
    let d = `M0 ${n(f(0))}`;
    for (let x = 5; x <= W; x += 5) d += `L${x} ${n(f(x))}`;
    return d;
  };
  const below = (f: (x: number) => number) => `${curve(f)}V${H}H0Z`;
  let loops = '';
  for (let k = 0; k < 10; k++) {
    // Capillaries rise into the papillae, where the boundary is highest.
    const x = 19 * (1.5 * Math.PI + 2 * Math.PI * k);
    if (x > W || FOLLICLES.some((f) => Math.abs(x - f) < 42)) continue;
    const y = base(x) + 16;
    loops += `M${n(x - 12)} 286C${n(x - 14)} 240 ${n(x - 7)} 215 ${n(x - 6)} ${n(y + 6)}a6 6 0 0 1 12 0C${n(x + 7)} 215 ${n(x + 14)} 240 ${n(x + 12)} 286`;
  }
  const fat: number[][] = [];
  for (let row = 0; row < 4; row++)
    for (let i = 0; i < 24; i++) {
      const x = i * 50 + (row % 2) * 25;
      fat.push([x + random() * 5, 366 + row * 42 + random() * 4, 23 + random() * 3]);
    }
  return {
    fat,
    loops,
    deep: curve((x) => 290 + 5 * Math.sin(x / 80)),
    glow: curve((x) => base(x) - 9),
    areas: [below(top), below(base), below(floor)],
  };
})();

export default function Layers() {
  const [active, setActive] = useState(1);
  const layer = LAYERS[active];
  const on = (i: number) => `layer ${i === active ? 'on' : ''}`;
  return (
    <section className="layers" aria-labelledby="layers-title">
      <div className="container">
        <div className="section-head">
          <h2 id="layers-title">Keluhan di permukaan bisa berawal lebih dalam</h2>
        </div>
        <div className="layer-picker" role="group" aria-label="Lapisan kulit">
          <Segments value={layer.name}>
            {LAYERS.map((l, i) => (
              <button
                key={l.name}
                type="button"
                aria-pressed={i === active}
                data-on={i === active || undefined}
                onClick={() => setActive(i)}
              >
                {l.name}
              </button>
            ))}
          </Segments>
        </div>
        <svg
          className="plate"
          viewBox={`0 0 ${W} ${H}`}
          preserveAspectRatio="xMidYMid slice"
          role="img"
          aria-label={`Ilustrasi penampang kulit. Lapisan yang disorot: ${layer.name}.`}
        >
          <defs>
            {['epi', 'derm', 'fat', 'cell'].map((id) => (
              <linearGradient key={id} id={`g-${id}`} x1="0" y1="0" x2="0" y2="1">
                <stop className={`${id}-a`} />
                <stop offset="1" className={`${id}-b`} />
              </linearGradient>
            ))}
          </defs>
          <g className={on(0)} onClick={() => setActive(0)}>
            <path d={PLATE.areas[0]} fill="url(#g-epi)" />
            <path d={PLATE.glow} className="pigment" />
          </g>
          <g className={on(1)} onClick={() => setActive(1)}>
            <path d={PLATE.areas[1]} fill="url(#g-derm)" />
            <path d={PLATE.loops} className="vessel" />
            <path d={PLATE.deep} className="vessel wide" />
          </g>
          <g className={on(2)} onClick={() => setActive(2)}>
            <path d={PLATE.areas[2]} fill="url(#g-fat)" />
            {PLATE.fat.map(([x, y, r], i) => (
              <circle key={i} cx={x} cy={y} r={r} fill="url(#g-cell)" />
            ))}
          </g>
          {FOLLICLES.map((x, i) => (
            <g key={x} className={`follicle ${on(1)}`} onClick={() => setActive(1)}>
              <path
                className="gland"
                d={`M${x + 8} 186c10-18 40-20 46-2s-6 34-22 34-26-8-26-16Z`}
              />
              <path
                className="sheath"
                d={`M${x - 10} 62c3 70 1 120-7 172-5 34 5 48 18 48s23-14 18-48c-8-52-10-102-7-172Z`}
              />
              <path
                className="hair"
                d={`M${x + 1} 262C${x + 3} 180 ${x + 1} 110 ${x + (i % 2 ? 22 : -18)} 0`}
              />
            </g>
          ))}
        </svg>
        <div className="layer-text" aria-live="polite">
          <p>{layer.text}</p>
          <p className="layer-links">
            {layer.links.map(([name, id]) => (
              <Link key={id} to={`/panduan/${id}`}>
                {name}
              </Link>
            ))}
          </p>
        </div>
      </div>
    </section>
  );
}

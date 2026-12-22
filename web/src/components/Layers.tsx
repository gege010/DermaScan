import { useState } from 'react';
import { Link } from 'react-router-dom';
import { Loop } from './Ink';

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

/** An anatomical plate in ink, drawn once from a fixed seed. */
const W = 1100;
const FOLLICLES = [150, 520, 905];
const PLATE = (() => {
  let seed = 7;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const n = (v: number) => v.toFixed(1);
  const base = (x: number) => 126 + 15 * Math.sin(x / 17) + 5 * Math.sin(x / 41);
  const floor = (x: number) => 318 + 9 * Math.sin(x / 90) + 5 * Math.sin(x / 37);
  const curve = (f: (x: number) => number, step = 6) => {
    let d = `M0 ${n(f(0))}`;
    for (let x = step; x <= W; x += step) d += `L${x} ${n(f(x))}`;
    return d;
  };
  const clear = (x: number, y: number, r = 24) =>
    FOLLICLES.every((f) => Math.abs(x - f) > (y > 160 && y < 215 ? r + 26 : r));
  let cells = '';
  let nuclei = '';
  for (let row = 0; row < 7; row++) {
    const y = 58 + row * 13;
    for (let x = (row % 2) * 9; x < W; x += 18) {
      if (y > base(x) - 8 || !clear(x, y, 20)) continue;
      const ry = 2.6 + row * 0.55;
      const cx = x + random() * 3;
      cells += `M${n(cx - 7.6)} ${y}a7.6 ${n(ry)} 0 1 0 15.2 0a7.6 ${n(ry)} 0 1 0-15.2 0`;
      if (row > 1) nuclei += `M${n(cx)} ${n(y + random())}h.1`;
    }
  }
  let fibres = '';
  for (let i = 0; i < 620; i++) {
    const x = random() * W;
    const y = 150 + random() * 160;
    if (y < base(x) + 14 || y > floor(x) - 8 || !clear(x, y, 34)) continue;
    const l = 14 + random() * 26;
    const a = (random() - 0.5) * 12;
    fibres += `M${n(x)} ${n(y)}q${n(l / 4)} ${n(a - 5)} ${n(l / 2)} ${n(a / 2)}t${n(l / 2)} ${n(a / 2)}`;
  }
  let vessels = `${curve((x) => 288 + 9 * Math.sin(x / 70), 10)}`;
  for (let k = 0; k < 11; k++) {
    // Capillary loops rise into the papillae, where the boundary is highest.
    const x = 17 * (1.5 * Math.PI + 2 * Math.PI * k);
    if (x > W || !clear(x, 150, 40)) continue;
    const top = base(x) + 12;
    vessels += `M${n(x - 9)} 286C${n(x - 16)} 230 ${n(x + 4)} 200 ${n(x - 5)} ${n(top + 8)}q-1-9 5-9t6 10C${n(x + 14)} 205 ${n(x + 2)} 235 ${n(x + 12)} 290`;
  }
  let fat = '';
  for (let row = 0; row < 4; row++)
    for (let i = 0; i < 30; i++) {
      const x = i * 40 + (row % 2) * 20 + random() * 6;
      const y = 346 + row * 33;
      const r = 17 + random() * 4;
      fat += `M${n(x - r)} ${y}c0-${n(r * 1.2)} ${n(r * 2)}-${n(r * 1.25)} ${n(r * 2)} 0s-${n(r * 2.05)} ${n(r * 1.1)}-${n(r * 2)} 0`;
    }
  const horn = [0, 5, 10].map((o) => curve((x) => 40 + o + 2.4 * Math.sin(x / 26 + o))).join('');
  const area = (top: string, bottom: (x: number) => number) => {
    let d = top;
    for (let x = W; x >= 0; x -= 6) d += `L${x} ${n(bottom(x))}`;
    return `${d}Z`;
  };
  return {
    cells,
    nuclei,
    fibres,
    vessels,
    fat,
    horn,
    base: curve(base),
    floor: curve(floor),
    areas: [
      area(
        curve((x) => 40 + 2.4 * Math.sin(x / 26)),
        base,
      ),
      area(curve(base), floor),
      area(curve(floor), () => 460),
    ],
  };
})();

export default function Layers() {
  const [active, setActive] = useState(1);
  const layer = LAYERS[active];
  const on = (i: number) => (i === active ? 'on' : '');
  return (
    <section className="layers" aria-labelledby="layers-title">
      <div className="layers-text">
        <h2 id="layers-title">Keluhan di permukaan bisa berawal lebih dalam</h2>
        <div aria-live="polite">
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
      <div className="plate">
        <div className="plate-labels" role="group" aria-label="Lapisan kulit">
          {LAYERS.map((l, i) => (
            <button
              key={l.name}
              type="button"
              aria-pressed={i === active}
              onClick={() => setActive(i)}
            >
              <span>
                {l.name}
                {i === active && <Loop />}
              </span>
            </button>
          ))}
        </div>
        <svg
          viewBox={`0 0 ${W} 460`}
          preserveAspectRatio="xMinYMid slice"
          role="img"
          aria-label={`Ilustrasi penampang kulit. Lapisan yang disorot: ${layer.name}.`}
        >
          {PLATE.areas.map((d, i) => (
            <path key={i} d={d} className={`tint ${on(i)}`} onClick={() => setActive(i)} />
          ))}
          <g className={`ink ${on(2)}`}>
            <path d={PLATE.fat} />
            <path d={PLATE.floor} className="edge" />
          </g>
          <g className={`ink ${on(1)}`}>
            <path d={PLATE.fibres} className="fine" />
            <path d={PLATE.vessels} className="vessel" />
          </g>
          <g className={`ink ${on(0)}`}>
            <path d={PLATE.cells} className="fine" />
            <path d={PLATE.nuclei} className="nuclei" />
            <path d={PLATE.horn} />
            <path d={PLATE.base} className="edge" />
          </g>
          {FOLLICLES.map((x, i) => (
            <g key={x} className={`ink follicle ${on(1)}`}>
              <path
                d={`M${x + 11} 168c22-16 42-4 38 18s-34 24-40 8c-4-8-2-18 2-26Zm8 8c8-6 20-2 20 8m-18 4c8 6 14 4 18-2`}
              />
              <path
                d={`M${x - 11} 42c4 78 0 122-9 178-6 34 6 48 20 48s26-14 20-48c-9-56-13-100-9-178`}
              />
              <path d={`M${x - 8} 262c2-16 16-16 18 0`} />
              <path
                className="hair"
                d={`M${x + 1} 248C${x + 5} 170 ${x + 1} 100 ${x + (i % 2 ? 26 : -22)} 0`}
              />
            </g>
          ))}
        </svg>
      </div>
    </section>
  );
}

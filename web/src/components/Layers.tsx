import { useState } from 'react';
import { Link } from 'react-router-dom';

const LAYERS = [
  {
    name: 'Epidermis',
    range: [70, 150],
    text: 'Pelindung terluar, tempat pigmen dibuat. Kulit kering, bercak warna, dan tahi lalat yang umum berawal di sini.',
    links: [
      ['Kulit kering', 'dry-skin'],
      ['Bercak gelap', 'dark-marks'],
      ['Tahi lalat', 'changing-skin'],
    ],
  },
  {
    name: 'Dermis',
    range: [150, 330],
    text: 'Berisi pembuluh darah, saraf, folikel rambut, dan kelenjar minyak. Jerawat terbentuk di folikelnya. Rasa gatal dan nyeri ditangkap saraf di sini dan di epidermis.',
    links: [
      ['Jerawat', 'acne'],
      ['Kulit gatal', 'itchy-skin'],
    ],
  },
  {
    name: 'Subkutis',
    range: [330, 420],
    text: 'Lapisan lemak yang menahan benturan dan menjaga suhu tubuh. Infeksi yang mencapai lapisan ini membuat kulit bengkak, panas, dan nyeri.',
    links: [['Tanda bahaya', 'serious-rash']],
  },
] as const;

const wave = (y: number, a: number, n: number) => {
  const step = 1200 / n;
  let d = `M0 ${y}`;
  for (let i = 0; i < n; i++)
    d += `q${step / 4} ${i % 2 ? a : a * 1.5} ${step / 2} 0t${step / 2} 0`;
  return d;
};

export default function Layers() {
  const [active, setActive] = useState(1);
  const layer = LAYERS[active];
  return (
    <section className="layers" aria-labelledby="layers-title">
      <div className="layers-text">
        <h2 id="layers-title">Keluhan di permukaan bisa berawal lebih dalam</h2>
        <div className="layer-tabs" role="group" aria-label="Lapisan kulit">
          {LAYERS.map((l, i) => (
            <button
              key={l.name}
              type="button"
              aria-pressed={i === active}
              onClick={() => setActive(i)}
            >
              {l.name}
            </button>
          ))}
        </div>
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
      <svg
        className="cross-section"
        viewBox="0 0 1200 420"
        preserveAspectRatio="xMidYMid slice"
        role="img"
        aria-label={`Ilustrasi penampang kulit. Lapisan yang disorot: ${layer.name}.`}
      >
        <rect y="312" width="1200" height="108" className="fat" />
        {[...Array(34)].map((_, i) => (
          <circle
            key={i}
            cx={i * 37 - 10 + (i % 3) * 5}
            cy={i % 2 ? 362 : 398}
            r={20 + (i % 4) * 2}
            className="fat-cell"
          />
        ))}
        <path d={`${wave(330, 9, 9)}V120H0Z`} className="dermis" />
        <path
          d="M0 300C200 270 260 320 420 292S700 306 860 284s220 22 340 0"
          className="vessel big"
        />
        {[90, 300, 480, 700, 900, 1110].map((x, i) => (
          <path
            key={x}
            d={`M${x} 298C${x - 14} 250 ${x + 22} 226 ${x + 4} ${190 - (i % 2) * 8}q-4-22 12-24t14 26q-6 30 10 100`}
            className="vessel"
          />
        ))}
        <path d={`${wave(138, 12, 24)}V72H0Z`} className="epidermis" />
        <path
          d="M0 72q50-7 100 0t100 0 100 0 100 0 100 0 100 0 100 0 100 0 100 0 100 0 100 0 100 0V84H0Z"
          className="horn"
        />
        {[210, 620, 1010].map((x, i) => (
          <g key={x} className="follicle">
            <path
              d={`M${x - 11} 72c4 80-2 120-13 170q-8 34 13 38t21-24C${x + 12} 200 ${x + 9} 150 ${x + 11} 72Z`}
            />
            <path
              d={`M${x - 2} 262C${x + 4} 180 ${x} 110 ${x + (i % 2 ? 46 : -40)} 0`}
              className="hair"
            />
            <path
              d={`M${x + 10} 170c26-14 44 2 40 22s-34 22-42 4Z`}
              className={i === 1 ? 'gland swollen' : 'gland'}
            />
          </g>
        ))}
        <ellipse cx="620" cy="72" rx="34" ry="17" className="bump" />
        <path d="M404 134c4-26 26-36 52-34s44 12 46 36c-22 14-74 14-98-2Z" className="pigment" />
        <g className="layer-frame" style={{ transform: `translateY(${layer.range[0]}px)` }}>
          <path d="M0 1h1200" />
          <path d={`M0 ${layer.range[1] - layer.range[0] - 1}h1200`} />
        </g>
        <rect width="1200" height={Math.max(0, layer.range[0] - 0)} className="dim" />
        <rect y={layer.range[1]} width="1200" height={420 - layer.range[1]} className="dim" />
      </svg>
    </section>
  );
}

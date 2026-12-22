import type { JournalEntry } from '../storage';

const W = 640;
const H = 210;
const LEFT = 26;
const day = (d: string | number) =>
  new Date(d).toLocaleDateString('id-ID', { day: 'numeric', month: 'short' });

/** One line per body area would tangle, so the journal shows one area at a time. */
export default function LevelChart({ entries, area }: { entries: JournalEntry[]; area: string }) {
  const points = entries
    .filter((e) => e.area === area && e.level !== undefined)
    .map((e) => ({ id: e.id, t: Date.parse(e.date), level: e.level! }))
    .sort((a, b) => a.t - b.t);
  if (points.length < 2) return null;
  const from = points[0].t;
  const span = Math.max(points[points.length - 1].t - from, 1);
  const x = (t: number) => LEFT + 10 + ((t - from) / span) * (W - LEFT - 30);
  const y = (level: number) => 14 + (1 - level / 10) * (H - 48);
  const last = points[points.length - 1];
  return (
    <figure className="level-chart">
      <figcaption>
        Tingkat gangguan di {area.toLowerCase()}, {points.length} catatan
      </figcaption>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Dari ${points[0].level} pada ${day(from)} menjadi ${last.level} pada ${day(last.t)}, skala 0 sampai 10.`}
      >
        {[0, 5, 10].map((v) => (
          <g key={v}>
            <path d={`M${LEFT} ${y(v)}H${W}`} className="grid" />
            <text x={LEFT - 8} y={y(v) + 4} textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <polyline points={points.map((p) => `${x(p.t)},${y(p.level)}`).join(' ')} />
        {points.map((p) => (
          <g key={p.id} className="point">
            <circle cx={x(p.t)} cy={y(p.level)} r="5" />
            <circle cx={x(p.t)} cy={y(p.level)} r="16" className="hit">
              <title>{`${day(p.t)}: ${p.level} dari 10`}</title>
            </circle>
          </g>
        ))}
        <text x={x(from) - 10} y={H - 6}>
          {day(from)}
        </text>
        {day(last.t) !== day(from) && (
          <text x={x(last.t) + 10} y={H - 6} textAnchor="end">
            {day(last.t)}
          </text>
        )}
      </svg>
    </figure>
  );
}

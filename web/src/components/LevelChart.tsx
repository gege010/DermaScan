import type { JournalEntry } from '../storage';
import SkinPatch from './SkinPatch';

const W = 640;
const H = 240;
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
  const x = (t: number) => LEFT + 24 + ((t - from) / span) * (W - LEFT - 50);
  const y = (level: number) => 24 + (1 - level / 10) * (H - 76);
  const last = points[points.length - 1];
  // Lens views need room; a long journal falls back to plain dots.
  const views = points.length <= 10;
  return (
    <figure className="level-chart">
      <figcaption>
        Tingkat gangguan di {area.toLowerCase()}, {points.length} catatan
      </figcaption>
      <div>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={`Dari ${points[0].level} pada ${day(from)} menjadi ${last.level} pada ${day(last.t)}, skala 0 sampai 10.`}
        >
          {[0, 5, 10].map((v) => (
            <g key={v}>
              <path d={`M${LEFT} ${y(v)}H${W}`} className="grid" />
              <text x={LEFT - 8} y={y(v) + 5} textAnchor="end">
                {v}
              </text>
            </g>
          ))}
          <polyline points={points.map((p) => `${x(p.t)},${y(p.level)}`).join(' ')} />
          {!views &&
            points.map((p) => (
              <circle key={p.id} cx={x(p.t)} cy={y(p.level)} r="5">
                <title>{`${day(p.t)}: ${p.level} dari 10`}</title>
              </circle>
            ))}
          <text x={x(from) - 14} y={H - 6}>
            {day(from)}
          </text>
          {day(last.t) !== day(from) && (
            <text x={x(last.t) + 16} y={H - 6} textAnchor="end">
              {day(last.t)}
            </text>
          )}
        </svg>
        {views &&
          points.map((p) => (
            <span
              key={p.id}
              className="lens-view point"
              title={`${day(p.t)}: ${p.level} dari 10`}
              style={{ left: `${(x(p.t) / W) * 100}%`, top: `${(y(p.level) / H) * 100}%` }}
            >
              <SkinPatch kind={`level${p.level}`} />
            </span>
          ))}
      </div>
    </figure>
  );
}

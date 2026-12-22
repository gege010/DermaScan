import { useState } from 'react';
import type { PointerEvent } from 'react';
import type { JournalEntry } from '../storage';
import Skin from './Skin';

const W = 640;
const H = 280;
const LEFT = 34;
const RIGHT = W - 22;
const day = (d: string | number) =>
  new Date(d).toLocaleDateString('id-ID', { day: 'numeric', month: 'short' });
const y = (level: number) => 22 + (1 - level / 10) * (H - 66);

/** One line per body area would tangle, so the journal shows one area at a time. */
export default function LevelChart({ entries, area }: { entries: JournalEntry[]; area: string }) {
  const [picked, setPicked] = useState<number | null>(null);
  const points = entries
    .filter((e) => e.area === area && e.level !== undefined)
    .map((e) => ({ id: e.id, t: Date.parse(e.date), level: e.level! }))
    .sort((a, b) => a.t - b.t);
  if (points.length < 2) return null;
  const from = points[0].t;
  const last = points[points.length - 1];
  const span = Math.max(last.t - from, 1);
  const x = (t: number) => LEFT + 14 + ((t - from) / span) * (RIGHT - LEFT - 14);
  const spots = points.map((p) => ({ ...p, x: x(p.t), y: y(p.level) }));
  // Horizontal control points keep the curve inside the recorded values.
  const line = spots
    .map((p, i) => {
      if (!i) return `M${p.x} ${p.y}`;
      const middle = (spots[i - 1].x + p.x) / 2;
      return `C${middle} ${spots[i - 1].y} ${middle} ${p.y} ${p.x} ${p.y}`;
    })
    .join('');
  const at = picked === null ? null : spots[Math.min(picked, spots.length - 1)];

  function follow(e: PointerEvent<SVGSVGElement>) {
    const box = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    setPicked(
      spots.reduce(
        (best, p, i) => (Math.abs(p.x - px) < Math.abs(spots[best].x - px) ? i : best),
        0,
      ),
    );
  }
  return (
    <figure className="level-chart">
      <figcaption>
        Tingkat gangguan di {area.toLowerCase()}, {points.length} catatan
      </figcaption>
      <div className="plot">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={`Dari ${points[0].level} pada ${day(from)} menjadi ${last.level} pada ${day(last.t)}, skala 0 sampai 10.`}
          onPointerMove={follow}
          onPointerDown={follow}
          onPointerLeave={() => setPicked(null)}
        >
          <defs>
            <linearGradient id="level-fill" x1="0" y1="0" x2="0" y2="1">
              <stop className="fill-a" />
              <stop offset="1" className="fill-b" />
            </linearGradient>
          </defs>
          {[0, 5, 10].map((v) => (
            <g key={v}>
              <path d={`M${LEFT} ${y(v)}H${W}`} className="grid" />
              <text x={LEFT - 10} y={y(v) + 5} textAnchor="end">
                {v}
              </text>
            </g>
          ))}
          <path
            d={`${line}L${spots[spots.length - 1].x} ${y(0)}L${spots[0].x} ${y(0)}Z`}
            fill="url(#level-fill)"
          />
          {at && <path d={`M${at.x} ${y(10)}V${y(0)}`} className="cross" />}
          <path d={line} className="line" />
          {spots.map((p) => (
            <circle key={p.id} cx={p.x} cy={p.y} r={p === at ? 8 : 5.5} />
          ))}
          <text x={spots[0].x - 4} y={H - 6}>
            {day(from)}
          </text>
          {day(last.t) !== day(from) && (
            <text x={RIGHT + 6} y={H - 6} textAnchor="end">
              {day(last.t)}
            </text>
          )}
        </svg>
        {at && (
          <div
            className="chart-tip"
            aria-hidden="true"
            style={{
              left: `clamp(86px, ${(at.x / W) * 100}%, calc(100% - 86px))`,
              top: `${(at.y / H) * 100}%`,
            }}
          >
            <Skin kind={`level${at.level}`} />
            <span>
              <strong>{at.level} dari 10</strong>
              {day(at.t)}
            </span>
          </div>
        )}
      </div>
    </figure>
  );
}

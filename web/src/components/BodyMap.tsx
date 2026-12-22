import { AREAS } from '../triage';

/** One half is drawn; paired regions are mirrored around x = 60. */
const FRONT = [
  { id: 'scalp', d: 'M45 27C44 14 51 8 60 8s16 6 15 19q-15-9-30 0Z' },
  { id: 'face', d: 'M45 28.5q15-9 30 0C75 40 68 48 60 48S45 40 45 28.5Z' },
  { id: 'neck', d: 'M52.5 47.5q7.5 3 15 0l.5 9q4 4 10 5.5H42q6-1.5 10-5.5Z' },
  {
    id: 'torso',
    d: 'M42 63.5h36q8 1 11 8l-6 24q-3 14-1 26 4 14 5 28H33q1-14 5-28 2-12-1-26l-6-24q3-7 11-8Z',
  },
  { id: 'arms', d: 'M29 71q-7 4-8 19l-6 28-5 28h8.5l8.5-26 7.5-23q-2.5-15-5.5-26Z', pair: true },
  { id: 'hands', d: 'M9.5 147.5h9q1 8-1 14-2 6-6 6-5-1-5-8 0-6 3-12Z', pair: true },
  {
    id: 'legs',
    d: 'M33 151h26l-1 22q-1 14-4 28 1 14-2 28l-3 23h-9l-3-24q-4-14-1-28-4-26-3-49Z',
    pair: true,
  },
  { id: 'feet', d: 'M40 253.5h9q2 8 0 13-2 4-8 4-8 0-9-4 5-5 8-13Z', pair: true },
];
const BACK = FRONT.filter((r) => r.id !== 'face').map((r) =>
  r.id === 'scalp'
    ? { ...r, d: 'M45 28C44 14 51 8 60 8s16 6 15 20c0 12-7 20-15 20S45 40 45 28Z' }
    : r.id === 'torso'
      ? { ...r, id: 'back' }
      : r,
);

export default function BodyMap({
  value,
  onChange,
  invalid,
}: {
  value: string;
  onChange: (id: string) => void;
  invalid?: boolean;
}) {
  return (
    <div className="body-map">
      <svg viewBox="0 0 250 296" aria-hidden="true">
        {[FRONT, BACK].map((side, i) => (
          <g key={i} transform={`translate(${i * 130} 0)`}>
            {side.map(({ id, d, pair }) => (
              <g
                key={id}
                className={`region ${value === id ? 'on' : ''}`}
                onClick={() => onChange(id)}
              >
                <path d={d} />
                {pair && <path d={d} transform="matrix(-1 0 0 1 120 0)" />}
              </g>
            ))}
            <text x="60" y="290" textAnchor="middle">
              {i ? 'Belakang' : 'Depan'}
            </text>
          </g>
        ))}
      </svg>
      <div className="area-list" role="radiogroup" aria-label="Bagian tubuh" aria-invalid={invalid}>
        {AREAS.map((a) => (
          <label className="option" key={a.id}>
            <input
              type="radio"
              name="area"
              checked={value === a.id}
              onChange={() => onChange(a.id)}
            />
            {a.label}
          </label>
        ))}
      </div>
    </div>
  );
}

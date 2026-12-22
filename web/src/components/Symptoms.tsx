import { Link } from 'react-router-dom';
import { SYMPTOMS } from '../triage';
import { Ring } from './Ink';
import { Lens } from './SkinPatch';

const SKIN: Record<string, string> = {
  itch: 'level5',
  dryness: 'dry',
  redness: 'rash',
  breakouts: 'papules',
  pain: 'blisters',
  discoloration: 'dark',
  nails: 'pits',
  changing_mole: 'mole',
  nonhealing: 'wound',
};
/** Every complaint is shown as skin under the lens; choosing one rings it. */
export function SymptomPicker({
  value,
  onToggle,
}: {
  value: string[];
  onToggle: (id: string) => void;
}) {
  return (
    <div className="symptoms">
      {SYMPTOMS.map((s) => (
        <label className="symptom" key={s.id}>
          <input type="checkbox" checked={value.includes(s.id)} onChange={() => onToggle(s.id)} />
          <span className="symptom-view" aria-hidden="true">
            <Lens kind={SKIN[s.id]} />
            <Ring size={130} />
          </span>
          <span>{s.label}</span>
        </label>
      ))}
    </div>
  );
}
export function SymptomLinks() {
  return (
    <ul className="symptoms">
      {SYMPTOMS.map((s) => (
        <li key={s.id}>
          <Link className="symptom" to={`/periksa?gejala=${s.id}`}>
            <span className="symptom-view" aria-hidden="true">
              <Lens kind={SKIN[s.id]} />
              <Ring size={130} />
            </span>
            <span>{s.label}</span>
          </Link>
        </li>
      ))}
    </ul>
  );
}

import { Link } from 'react-router-dom';
import { SYMPTOMS } from '../triage';
import Icon from './Icon';
import Skin from './Skin';

const KIND: Record<string, string> = {
  itch: 'level5',
  dryness: 'dry',
  redness: 'rash',
  breakouts: 'papules',
  pain: 'blisters',
  discoloration: 'dark',
  nails: 'pits',
  changing_mole: 'mole',
  acral: 'streak',
  nonhealing: 'wound',
};
/** Every complaint is shown on skin, so it can be recognised before it is read. */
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
          <Skin kind={KIND[s.id]} />
          <span>{s.label}</span>
          <span className="control checkbox" aria-hidden="true">
            <Icon name="check" size={18} />
          </span>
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
            <Skin kind={KIND[s.id]} />
            <span>{s.label}</span>
            <Icon name="open" />
          </Link>
        </li>
      ))}
    </ul>
  );
}

import type { ReactNode } from 'react';
import Icon from './Icon';

/**
 * A list row with a checkbox, a radio button or a switch. The native input covers the row,
 * so the whole row is the target. A switch takes effect at once; a checkbox waits for the form.
 */
export function Choice({
  type = 'checkbox',
  name,
  checked,
  onChange,
  invalid,
  className = '',
  children,
}: {
  type?: 'checkbox' | 'radio' | 'switch';
  name?: string;
  checked: boolean;
  onChange: () => void;
  invalid?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <label className={`choice ${className}`}>
      <input
        type={type === 'radio' ? 'radio' : 'checkbox'}
        role={type === 'switch' ? 'switch' : undefined}
        name={name}
        checked={checked}
        aria-invalid={invalid || undefined}
        onChange={onChange}
      />
      <span className={`control ${type}`} aria-hidden="true">
        {type !== 'radio' && <Icon name="check" size={type === 'switch' ? 16 : 18} />}
      </span>
      <span className="choice-text">{children}</span>
    </label>
  );
}

/** A connected button group. The child that carries `data-on` is the selected one. */
export function Segments({
  className = '',
  children,
}: {
  className?: string;
  children: ReactNode;
}) {
  return <div className={`segments ${className}`}>{children}</div>;
}

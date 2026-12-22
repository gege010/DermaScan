import type { ReactNode } from 'react';

/** A ring drawn with a surgical skin marker. The overlap at the top is deliberate. */
export const RING = 'M58 7C30 1 6 20 6 50c0 27 20 45 46 44 26-1 43-20 42-46C93 22 74 5 43 10';
export function Ring({ size }: { size: number }) {
  return (
    <svg className="ring" viewBox="0 0 100 100" aria-hidden="true">
      <path pathLength="1" strokeWidth={350 / size} d={RING} />
    </svg>
  );
}
/** The same marker, stretched around a word. The parent must be position: relative. */
export function Loop() {
  return (
    <svg className="loop" viewBox="0 0 200 60" preserveAspectRatio="none" aria-hidden="true">
      <path
        vectorEffect="non-scaling-stroke"
        d="M146 5C92-1 13 4 5 28s60 30 106 28 87-11 84-31S130 0 58 10"
      />
    </svg>
  );
}
/** Checkbox and radio: a spot that gets ringed, like the logo. */
export function Choice({
  type = 'checkbox',
  name,
  checked,
  onChange,
  invalid,
  className = '',
  children,
}: {
  type?: 'checkbox' | 'radio';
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
        type={type}
        name={name}
        checked={checked}
        aria-invalid={invalid || undefined}
        onChange={onChange}
      />
      <span className="mark" aria-hidden="true">
        <Ring size={34} />
      </span>
      <span>{children}</span>
    </label>
  );
}
/** Hand-drawn list marks: do, avoid, watch. */
export function Mark({ kind }: { kind: 'do' | 'avoid' | 'watch' }) {
  return (
    <svg className={`mark-icon ${kind}`} viewBox="0 0 24 24" aria-hidden="true">
      <path
        d={
          kind === 'do'
            ? 'M3.5 13.2c2.2 1.7 3.7 3.7 5 6.3C11.5 12.5 15.5 7.5 21 3.8'
            : kind === 'avoid'
              ? 'M4.5 5c5 4.3 9.5 9 14.5 14.5M19.5 4.5C14.5 9 9 14 5 19.8'
              : 'M13.5 3.5C8 2.5 3.5 6.5 3.5 12s4 9 9 8.7 8.5-4 8.2-9S16.5 3 10.5 4'
        }
      />
    </svg>
  );
}
/** Navigation icons, all built from the marker ring and one line weight. */
export function NavIcon({ name }: { name: 'check' | 'guide' | 'journal' | 'method' }) {
  return (
    <svg className="nav-icon" viewBox="0 0 28 28" aria-hidden="true">
      {name === 'check' && (
        <>
          <path d="M16 3.2C9 1.8 3 7 3 14s5 11.5 11.5 11.2S25.5 20 25 13.5 20 2.8 12.5 4.2" />
          <circle cx="14" cy="14" r="3.6" className="solid" />
        </>
      )}
      {name === 'guide' && (
        <>
          <circle cx="12" cy="12" r="8.7" />
          <path d="m18.5 18.5 6 6.3M8.5 17v-2.2M12 18v-3.2M15.5 17v-2.2" />
        </>
      )}
      {name === 'journal' && (
        <>
          <path d="M3 21.5c3.5-1 4.5-9 8-9s4 5 7 4 4-7.5 7-10.5" />
          <circle cx="11" cy="12.5" r="2.4" className="solid" />
          <circle cx="24.5" cy="6" r="2.4" className="solid" />
        </>
      )}
      {name === 'method' && (
        <path d="M2.5 7.5c4-2 7.5 2 11.5 0s7.5-2 11.5 0M2.5 14.5c2-3.5 4-3.5 5.7 0s4 3.5 5.8 0 4-3.5 5.8 0 3.7 3.5 5.7 0M2.5 22h23" />
      )}
    </svg>
  );
}

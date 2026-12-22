import { useLayoutEffect, useRef } from 'react';
import type { ReactNode } from 'react';
import { Check } from 'lucide-react';

/** Checkbox and radio rows. The native input covers the row, so the whole row is the target. */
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
      <span className="choice-text">{children}</span>
      <span className="tick" aria-hidden="true">
        <Check size={15} strokeWidth={3} />
      </span>
    </label>
  );
}

/**
 * A segmented control. The thumb slides to whichever child carries `data-on`,
 * so it works for buttons, radios and read-only scales.
 */
export function Segments({
  value,
  className = '',
  children,
}: {
  value: string;
  className?: string;
  children: ReactNode;
}) {
  const root = useRef<HTMLDivElement>(null);
  const thumb = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const place = () => {
      const on = root.current!.querySelector<HTMLElement>('[data-on]');
      const { style } = thumb.current!;
      style.opacity = on ? '1' : '0';
      if (!on) return;
      style.width = `${on.offsetWidth}px`;
      style.height = `${on.offsetHeight}px`;
      style.transform = `translate(${on.offsetLeft}px, ${on.offsetTop}px)`;
    };
    place();
    const observer = new ResizeObserver(place);
    observer.observe(root.current!);
    return () => observer.disconnect();
  }, [value]);
  return (
    <div className={`segments ${className}`} ref={root}>
      <span className="thumb" ref={thumb} aria-hidden="true" />
      {children}
    </div>
  );
}

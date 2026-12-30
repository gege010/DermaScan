import { useEffect, useId, useRef } from 'react';
import type { CSSProperties, ReactNode } from 'react';
import Icon from './Icon';
import type { IconName } from './icons';
import Skin from './Skin';

export function Dialog({
  open,
  title,
  icon,
  children,
  onClose,
}: {
  open: boolean;
  title: string;
  icon: IconName;
  children: ReactNode;
  onClose: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  useEffect(() => {
    if (!open) return;
    const dialog = ref.current;
    const previous = document.activeElement as HTMLElement | null;
    dialog?.showModal();
    // React's autoFocus fires on mount, before the dialog opens.
    dialog?.querySelector<HTMLElement>('[data-autofocus]')?.focus();
    return () => {
      if (dialog?.open) dialog.close();
      if (previous?.isConnected) previous.focus({ preventScroll: true });
      else document.getElementById('main')?.focus({ preventScroll: true });
    };
  }, [open]);
  return (
    <dialog
      ref={ref}
      className="dialog"
      aria-labelledby={titleId}
      onClick={(e) => e.target === e.currentTarget && onClose()}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
    >
      <div className="dialog-body">
        <Icon name={icon} />
        <h2 id={titleId}>{title}</h2>
        {children}
      </div>
    </dialog>
  );
}
/** A short confirmation at the bottom of the window that leaves by itself. */
export function Snackbar({ message, onDone }: { message: string; onDone: () => void }) {
  const done = useRef(onDone);
  done.current = onDone;
  useEffect(() => {
    if (!message) return;
    const timer = setTimeout(() => done.current(), 6000);
    return () => clearTimeout(timer);
  }, [message]);
  return (
    <p className="snackbar" role="status">
      {message}
    </p>
  );
}
const WORDS = ['Tidak terasa', 'Ringan', 'Cukup mengganggu', 'Sangat mengganggu'];
export const levelWord = (n: number) => WORDS[n === 0 ? 0 : n <= 3 ? 1 : n <= 6 ? 2 : 3];
/** The skin beside the slider reddens with the chosen level. */
export function LevelSlider({
  id,
  value,
  onChange,
}: {
  id: string;
  value: number;
  onChange: (value: number) => void;
}) {
  return (
    <div className="level">
      <Skin kind={`level${value}`} />
      <div>
        <label htmlFor={id}>Seberapa mengganggu?</label>
        <output htmlFor={id}>
          <strong key={value}>{value}</strong> {levelWord(value)}
        </output>
        <input
          id={id}
          type="range"
          min={0}
          max={10}
          value={value}
          style={{ '--at': value / 10 } as CSSProperties}
          aria-valuetext={`${value} dari 10, ${levelWord(value).toLowerCase()}`}
          onChange={(e) => onChange(Number(e.target.value))}
        />
        <div className="ends" aria-hidden="true">
          <span>Tidak terasa</span>
          <span>Sangat mengganggu</span>
        </div>
      </div>
    </div>
  );
}

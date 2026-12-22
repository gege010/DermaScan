import { useEffect, useId, useRef } from 'react';
import type { CSSProperties, ReactNode } from 'react';
import { X } from 'lucide-react';
import { Link } from 'react-router-dom';
import Skin from './Skin';

export function Brand() {
  return (
    <Link className="brand" to="/" aria-label="DermaScan, ke beranda">
      <span className="brand-mark" aria-hidden="true" />
      DermaScan
    </Link>
  );
}
export function Dialog({
  open,
  title,
  children,
  onClose,
}: {
  open: boolean;
  title: string;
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
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
    >
      <div className="dialog-heading">
        <h2 id={titleId}>{title}</h2>
        <button type="button" className="icon-button" onClick={onClose} aria-label="Tutup dialog">
          <X size={20} />
        </button>
      </div>
      {children}
    </dialog>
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
      </div>
    </div>
  );
}

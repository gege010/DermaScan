import { useEffect, useId, useRef } from 'react';
import type { ReactNode } from 'react';
import { X } from 'lucide-react';
import { Link } from 'react-router-dom';

/** A ring drawn with a surgical skin marker. The overlap at the top is deliberate. */
export function Ring({ size }: { size: number }) {
  return (
    <svg className="ring" viewBox="0 0 100 100" aria-hidden="true">
      <path
        pathLength="1"
        strokeWidth={350 / size}
        d="M58 7C30 1 6 20 6 50c0 27 20 45 46 44 26-1 43-20 42-46C93 22 74 5 43 10"
      />
    </svg>
  );
}
export function Brand() {
  return (
    <Link className="brand" to="/" aria-label="DermaScan, ke beranda">
      <span className="brand-mark" aria-hidden="true">
        <Ring size={31} />
      </span>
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
      <label htmlFor={id}>Seberapa mengganggu?</label>
      <output htmlFor={id}>
        <strong>{value}</strong> {levelWord(value)}
      </output>
      <input
        id={id}
        type="range"
        min={0}
        max={10}
        value={value}
        aria-valuetext={`${value} dari 10, ${levelWord(value).toLowerCase()}`}
        style={{ '--fill': `${value * 10}%` } as React.CSSProperties}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
}

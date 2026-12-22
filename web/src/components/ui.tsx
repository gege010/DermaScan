import { useEffect, useId, useRef } from 'react';
import type { ReactNode } from 'react';
import { X } from 'lucide-react';
import { Link } from 'react-router-dom';
import { Ring } from './Ink';
import SkinPatch from './SkinPatch';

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
      <div className="level-strip">
        <SkinPatch kind="heat" />
        <input
          id={id}
          type="range"
          min={0}
          max={10}
          value={value}
          aria-valuetext={`${value} dari 10, ${levelWord(value).toLowerCase()}`}
          onChange={(e) => onChange(Number(e.target.value))}
        />
        <svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">
          {[...Array(11)].map((_, i) => (
            <path key={i} vectorEffect="non-scaling-stroke" d={`M${i * 10} 0v${i % 5 ? 5 : 10}`} />
          ))}
        </svg>
      </div>
    </div>
  );
}

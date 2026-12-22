import { useEffect, useRef } from 'react';
import { useSession } from '../session';
import { drawSkin } from '../skin/renderer';
import type { Feature } from '../skin/renderer';

/** Every kind below matches the `skin` field of a guide. */
function features(kind: string, w: number, h: number): Feature[] {
  const at = (x: number, y: number, r: number, type: Feature['type']): Feature => ({
    x: x * w,
    y: y * h,
    r: r * Math.min(w, h),
    type,
  });
  if (kind.startsWith('level')) {
    const n = Number(kind.slice(5));
    return n ? [at(0.5, 0.5, 0.12 + n * 0.055, 'rash'), at(0.42, 0.56, n * 0.04, 'rash')] : [];
  }
  switch (kind) {
    case 'heat':
      return [...Array(9)].map((_, i) => ({
        x: (0.2 + i * 0.1) * w,
        y: (i % 2 ? 0.42 : 0.6) * h,
        r: (0.1 + i * 0.13) * h,
        type: 'rash',
      }));
    case 'wound':
      return [at(0.5, 0.5, 0.25, 'wound')];
    case 'mole':
      return [at(0.5, 0.5, 0.24, 'mole')];
    case 'papules':
      return [
        at(0.36, 0.38, 0.1, 'papule'),
        at(0.62, 0.3, 0.07, 'papule'),
        at(0.6, 0.62, 0.12, 'papule'),
        at(0.3, 0.68, 0.06, 'papule'),
        at(0.8, 0.52, 0.05, 'papule'),
      ];
    case 'dry':
      return [at(0.5, 0.5, 0.75, 'dry')];
    case 'rash':
      return [at(0.45, 0.48, 0.46, 'rash'), at(0.75, 0.7, 0.2, 'rash')];
    case 'ring':
      return [at(0.5, 0.5, 0.36, 'ring')];
    case 'dark':
      return [at(0.42, 0.46, 0.28, 'dark'), at(0.7, 0.66, 0.15, 'dark')];
    case 'pale':
      return [at(0.42, 0.42, 0.3, 'pale'), at(0.74, 0.7, 0.16, 'pale')];
    case 'freckles':
      return [at(0.5, 0.5, 0.8, 'freckles')];
    case 'pits':
      return [
        at(0.5, 0.52, 0.42, 'nail'),
        at(0.4, 0.36, 0.05, 'pit'),
        at(0.56, 0.44, 0.06, 'pit'),
        at(0.44, 0.58, 0.05, 'pit'),
        at(0.62, 0.62, 0.045, 'pit'),
      ];
    case 'blisters':
      return [
        at(0.5, 0.5, 0.5, 'rash'),
        at(0.42, 0.44, 0.17, 'blister'),
        at(0.68, 0.56, 0.11, 'blister'),
        at(0.46, 0.74, 0.08, 'blister'),
      ];
    default:
      return [];
  }
}
/** Skin seen through the dermatoscope: the frame every round picture shares. */
export function Lens({ kind, ticks }: { kind: string; ticks?: boolean }) {
  return (
    <span className="lens-view">
      <SkinPatch kind={kind} />
      {ticks && (
        <svg viewBox="0 0 200 200" aria-hidden="true">
          {[...Array(13)].map((_, i) => (
            <path key={i} d={`M${64 + i * 6} 190v${i % 3 ? -5 : -9}`} />
          ))}
        </svg>
      )}
    </span>
  );
}
export default function SkinPatch({ kind, className = '' }: { kind: string; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { tone } = useSession();
  useEffect(() => {
    const canvas = ref.current!;
    const seed = kind.length * 1.7;
    const draw = () => {
      const { clientWidth: w, clientHeight: h } = canvas;
      const scale = Math.max(
        kind === 'body' ? 6 : 9,
        Math.min(w, h) / (kind === 'pores' ? 9 : kind === 'body' ? 32 : 15),
      );
      const small = kind === 'body' || Math.min(w, h) < 60 ? { calm: 'all' as const } : {};
      drawSkin(canvas, tone.hex, { scale, features: features(kind, w, h), seed, ...small });
    };
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [kind, tone]);
  return <canvas ref={ref} className={`skin-patch ${className}`} aria-hidden="true" />;
}

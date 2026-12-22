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
  switch (kind) {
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
        at(0.4, 0.36, 0.05, 'pit'),
        at(0.56, 0.44, 0.06, 'pit'),
        at(0.44, 0.58, 0.05, 'pit'),
        at(0.62, 0.62, 0.045, 'pit'),
        at(0.52, 0.74, 0.04, 'pit'),
        at(0.66, 0.32, 0.04, 'pit'),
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
export default function SkinPatch({ kind, className = '' }: { kind: string; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { tone } = useSession();
  useEffect(() => {
    const canvas = ref.current!;
    const seed = kind.length * 1.7;
    const draw = () => {
      const { clientWidth: w, clientHeight: h } = canvas;
      const scale = Math.max(9, Math.min(w, h) / (kind === 'pores' ? 9 : 15));
      drawSkin(canvas, tone.hex, { scale, features: features(kind, w, h), seed });
    };
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [kind, tone]);
  return <canvas ref={ref} className={`skin-patch ${className}`} aria-hidden="true" />;
}

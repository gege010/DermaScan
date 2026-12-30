import { useEffect, useRef } from 'react';
import { useSession } from '../session';
import { drawSkin, whenSeen } from '../skin/renderer';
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
    return n ? [at(0.5, 0.48, 0.1 + n * 0.045, 'rash'), at(0.42, 0.55, n * 0.035, 'rash')] : [];
  }
  switch (kind) {
    case 'wound':
      return [at(0.5, 0.5, 0.25, 'wound')];
    case 'mole':
      return [at(0.48, 0.47, 0.2, 'mole')];
    case 'papules':
      return [
        at(0.36, 0.38, 0.1, 'papule'),
        at(0.62, 0.3, 0.07, 'papule'),
        at(0.6, 0.62, 0.12, 'papule'),
        at(0.3, 0.68, 0.06, 'papule'),
        at(0.79, 0.5, 0.05, 'papule'),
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
        at(0.5, 0.5, 0.34, 'nail'),
        at(0.44, 0.4, 0.035, 'pit'),
        at(0.56, 0.45, 0.04, 'pit'),
        at(0.45, 0.56, 0.035, 'pit'),
        at(0.58, 0.62, 0.03, 'pit'),
      ];
    case 'streak':
      return [at(0.5, 0.5, 0.34, 'nail'), at(0.5, 0.5, 0.34, 'streak')];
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
/** A window onto skin in the shape of the logo. Decorative: the text beside it names the condition. */
export default function Skin({ kind }: { kind: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { tone } = useSession();
  useEffect(() => {
    const canvas = ref.current!;
    return whenSeen(canvas, () => {
      const size = canvas.clientWidth;
      drawSkin(canvas, tone.hex, {
        scale: Math.min(12, Math.max(4, size / (kind === 'pores' ? 11 : 17))),
        globe: { x: size * 0.52, y: size * 0.58, r: size * 1.05 },
        features: features(kind, size, size),
        seed: kind.length * 1.7,
      });
    });
  }, [kind, tone]);
  return (
    <span className="skin" aria-hidden="true">
      <canvas ref={ref} />
    </span>
  );
}

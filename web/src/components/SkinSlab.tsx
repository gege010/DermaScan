import { useEffect, useRef } from 'react';
import type { ReactNode } from 'react';
import { useSession } from '../session';
import { drawSkin } from '../skin/renderer';
import type { Feature, Scene } from '../skin/renderer';

/** A block of evenly lit skin that text can sit on. Feature positions are 0-1. */
export default function SkinSlab({
  children,
  className = '',
  calm = 'all',
  features = [],
}: {
  children: ReactNode;
  className?: string;
  calm?: Scene['calm'];
  features?: Feature[];
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { tone } = useSession();
  const spots = JSON.stringify(features);
  useEffect(() => {
    const canvas = ref.current!;
    const observer = new ResizeObserver(() => {
      const { clientWidth: w, clientHeight: h } = canvas;
      const scaled = (JSON.parse(spots) as Feature[]).map((f) => ({
        ...f,
        x: f.x * w,
        y: f.y * h,
      }));
      drawSkin(canvas, tone.hex, { scale: 15, calm, seed: 3, features: scaled });
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [tone, calm, spots]);
  return (
    <div className={`skin-slab ${className}`}>
      <canvas ref={ref} aria-hidden="true" />
      {children}
    </div>
  );
}

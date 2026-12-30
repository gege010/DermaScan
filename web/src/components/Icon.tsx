import { ICONS } from './icons';
import type { IconName } from './icons';

/** Decorative: every icon sits beside a text label or inside a control that has a name. */
export default function Icon({ name, size = 24 }: { name: IconName; size?: number }) {
  return (
    <svg className="icon" viewBox="0 -960 960 960" width={size} height={size} aria-hidden="true">
      <path d={ICONS[name]} />
    </svg>
  );
}

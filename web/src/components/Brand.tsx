import { Link } from 'react-router-dom';

/**
 * A D made of skin: the thin outer band is the epidermis, the body is the dermis,
 * and the opening is the lens over the spot being checked. The spot follows the chosen skin tone.
 */
export function Mark({ spot = true }: { spot?: boolean }) {
  return (
    <svg className="mark" viewBox="11 4 42 56" aria-hidden="true">
      <path d="M15.25 6H25a26 26 0 0 1 0 52h-9.75a2.25 2.25 0 0 1 0-4.5H25a21.5 21.5 0 0 0 0-43h-9.75a2.25 2.25 0 0 1 0-4.5Z" />
      <path
        fillRule="evenodd"
        d="M18 14.5h7a17.5 17.5 0 0 1 0 35h-7a5 5 0 0 1-5-5v-25a5 5 0 0 1 5-5ZM20.5 32a6.5 6.5 0 1 0 13 0a6.5 6.5 0 1 0-13 0Z"
      />
      {spot && <circle cx="27" cy="32" r="6.5" className="mark-spot" />}
    </svg>
  );
}
export function Brand() {
  return (
    <Link className="brand" to="/" aria-label="DermaScan, ke beranda">
      <Mark />
      <span>DermaScan</span>
    </Link>
  );
}

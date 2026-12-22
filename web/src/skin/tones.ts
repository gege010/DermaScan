export type Tone = { name: string; hex: string; ink: string; mark: string; onMark: string };
const light = { ink: '#1b1238', mark: '#43259a', onMark: '#ffffff' };
const dark = { ink: '#ffffff', mark: '#ffffff', onMark: '#2c1770' };
/** Dark skin gets a white marker, as in clinics: violet ink does not show on it. */
export const TONES: Tone[] = [
  { name: 'Terang', hex: '#ecc9b0', ...light },
  { name: 'Kuning langsat', hex: '#dfb088', ...light },
  { name: 'Sawo matang', hex: '#c69069', ...light },
  { name: 'Cokelat', hex: '#8a583c', ...dark },
  { name: 'Cokelat tua', hex: '#5e3a29', ...dark },
  { name: 'Gelap', hex: '#3b251c', ...dark },
];

export type JournalEntry = {
  id: string;
  date: string;
  area: string;
  note: string;
  /** 0-10. Notes written before version 4 have `feeling` instead. */
  level?: number;
  feeling?: string;
};
export const JOURNAL_KEY = 'dermascan.journal.v1';
export function readEntries(): JournalEntry[] {
  try {
    const value = JSON.parse(localStorage.getItem(JOURNAL_KEY) || '[]');
    if (!Array.isArray(value)) return [];
    return value
      .filter(
        (v): v is JournalEntry =>
          v &&
          ['id', 'date', 'area', 'note'].every((k) => typeof v[k] === 'string') &&
          Number.isFinite(Date.parse(v.date)) &&
          v.note.length <= 2000 &&
          (v.level === undefined || (Number.isInteger(v.level) && v.level >= 0 && v.level <= 10)) &&
          (v.feeling === undefined || typeof v.feeling === 'string'),
      )
      .slice(0, 100);
  } catch {
    return [];
  }
}
export function storageEnabled() {
  try {
    return localStorage.getItem(JOURNAL_KEY) !== null;
  } catch {
    return false;
  }
}

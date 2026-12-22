import { createContext, useContext, useEffect, useState } from 'react';
import type { Dispatch, ReactNode, SetStateAction } from 'react';
import { TONES } from './skin/tones';
import type { Tone } from './skin/tones';
import { JOURNAL_KEY, readEntries, storageEnabled } from './storage';
import type { JournalEntry } from './storage';
import type { Answers } from './triage';

export type Draft = Answers & {
  noDanger: boolean;
  file: File | null;
  imageKind: 'clinical' | 'dermoscopy';
  consent: boolean;
};
export const emptyDraft: Draft = {
  danger: [],
  noDanger: false,
  symptoms: [],
  area: '',
  duration: '',
  severity: 3,
  file: null,
  imageKind: 'clinical',
  consent: false,
};
export type JournalForm = { note: string; area: string; level: number; editing: string | null };
export const emptyForm: JournalForm = { note: '', area: 'Wajah', level: 3, editing: null };

type Set<T> = Dispatch<SetStateAction<T>>;
type Session = {
  draft: Draft;
  setDraft: Set<Draft>;
  form: JournalForm;
  setForm: Set<JournalForm>;
  entries: JournalEntry[];
  setEntries: Set<JournalEntry[]>;
  persistent: boolean;
  setPersistent: Set<boolean>;
  tone: Tone;
  setTone: Set<Tone>;
};
const Context = createContext<Session | null>(null);

export function SessionProvider({ children }: { children: ReactNode }) {
  const [draft, setDraft] = useState(emptyDraft);
  const [form, setForm] = useState(emptyForm);
  const [entries, setEntries] = useState(readEntries);
  const [persistent, setPersistent] = useState(storageEnabled);
  const [tone, setTone] = useState(TONES[2]);

  useEffect(() => {
    const style = document.documentElement.style;
    style.setProperty('--skin', tone.hex);
    style.setProperty('--skin-ink', tone.ink);
    style.setProperty('--mark', tone.mark);
    style.setProperty('--on-mark', tone.onMark);
  }, [tone]);
  useEffect(() => {
    function sync(event: StorageEvent) {
      if (event.key !== JOURNAL_KEY && event.key !== null) return;
      setEntries(readEntries());
      setPersistent(storageEnabled());
    }
    window.addEventListener('storage', sync);
    return () => window.removeEventListener('storage', sync);
  }, []);
  const unsaved = !!form.note.trim();
  useEffect(() => {
    if (!unsaved) return;
    const guard = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener('beforeunload', guard);
    return () => window.removeEventListener('beforeunload', guard);
  }, [unsaved]);

  return (
    <Context.Provider
      value={{
        draft,
        setDraft,
        form,
        setForm,
        entries,
        setEntries,
        persistent,
        setPersistent,
        tone,
        setTone,
      }}
    >
      {children}
    </Context.Provider>
  );
}
export function useSession() {
  const context = useContext(Context);
  if (!context) throw new Error('SessionProvider is missing');
  return context;
}

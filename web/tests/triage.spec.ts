import { expect, test } from '@playwright/test';
import { DANGER, SYMPTOMS, assess, withPhoto } from '../src/triage';
import type { Answers } from '../src/triage';

const base: Answers = {
  danger: [],
  symptoms: ['itch'],
  area: 'face',
  duration: 'days',
  severity: 3,
};
const level = (patch: Partial<Answers>) => assess({ ...base, ...patch }).level;

test('danger signs win over every other answer', () => {
  for (const { id } of DANGER) {
    const expected = id === 'infection' ? 'today' : 'urgent';
    for (const s of SYMPTOMS) expect(level({ danger: [id], symptoms: [s.id] })).toBe(expected);
  }
  expect(level({ danger: ['infection', 'breathing'] })).toBe('urgent');
});

test('changing moles, dark acral marks and wounds that do not heal go to a dermatologist', () => {
  expect(level({ symptoms: ['changing_mole'], severity: 0 })).toBe('review');
  expect(level({ symptoms: ['itch', 'nonhealing'], severity: 0 })).toBe('review');
  expect(level({ symptoms: ['nails', 'acral'], severity: 0 })).toBe('review');
});

test('duration, severity and hard-to-judge symptoms lead to a consultation', () => {
  expect(level({})).toBe('selfcare');
  expect(level({ severity: 6 })).toBe('selfcare');
  expect(level({ severity: 7 })).toBe('consult');
  expect(level({ duration: 'months' })).toBe('consult');
  for (const id of ['pain', 'discoloration', 'nails'])
    expect(level({ symptoms: [id] })).toBe('consult');
});

test('every symptom gets something to do and something to watch', () => {
  for (const s of SYMPTOMS) {
    const g = assess({ ...base, symptoms: [s.id] });
    expect(g.doNow.length).toBeGreaterThan(1);
    expect(g.avoid.length).toBeGreaterThan(0);
    expect(g.watch.length).toBeGreaterThan(1);
  }
});

test('a photo raises the advice but never lowers it', () => {
  const home = assess(base);
  const raised = withPhoto(home, true);
  expect(raised.level).toBe('review');
  expect(raised.reasons).toHaveLength(1);
  expect(raised.watch.join(' ')).not.toContain('dua minggu');
  expect(withPhoto(home, false)).toBe(home);
  for (const danger of [['breathing'], ['infection']]) {
    const g = assess({ ...base, danger });
    expect(withPhoto(g, true)).toBe(g);
  }
});

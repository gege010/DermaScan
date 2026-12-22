import data from '../../content/education.json';
export type Guide = (typeof data)[number];
export const guides: Guide[] = data;
export const guideFor = (code: string) => guides.find((g) => g.labels.includes(code));
/** Guides that match the chosen symptoms, most specific first. */
export const guidesForSymptoms = (ids: string[]) =>
  guides
    .map((g) => ({ g, hits: g.symptoms.filter((s) => ids.includes(s)).length }))
    .filter((x) => x.hits)
    .sort((a, b) => b.hits - a.hits)
    .map((x) => x.g);

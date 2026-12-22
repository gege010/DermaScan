import type { ReactNode } from 'react';
import { areaLabel, describe, durationLabel } from '../triage';
import type { Answers } from '../triage';
import { levelWord } from './ui';

function Blank({ children, hint }: { children?: ReactNode; hint: string }) {
  return children ? <mark>{children}</mark> : <i className="blank">{hint}</i>;
}
/** The answers as one sentence that fills in as you go, ready to read to a doctor. */
export default function Story({ answers }: { answers: Answers }) {
  const complaint = describe({ ...answers, danger: [] }).map((s) => s.toLowerCase());
  const list = complaint.length > 1 ? complaint.join(', ') : complaint[0];
  return (
    <p className="story">
      Di <Blank hint="bagian tubuh">{answers.area && areaLabel(answers.area).toLowerCase()}</Blank>{' '}
      ada keluhan <Blank hint="keluhan">{list}</Blank>,{' '}
      {answers.duration === 'unknown' ? (
        <mark>tidak ingat sejak kapan</mark>
      ) : (
        <>
          sudah{' '}
          <Blank hint="berapa lama">
            {answers.duration && durationLabel(answers.duration).toLowerCase()}
          </Blank>
        </>
      )}
      . Rasanya <mark>{levelWord(answers.severity).toLowerCase()}</mark>.
    </p>
  );
}

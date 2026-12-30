/**
 * Symptom guidance, worked out in the browser. Nothing here is sent anywhere.
 * Conservative education based on the sources in content/education.json;
 * it is not a validated triage tool. Rules may only add urgency, never remove it.
 */
export type Level = 'urgent' | 'today' | 'review' | 'consult' | 'selfcare';

export const DANGER = [
  {
    id: 'breathing',
    label: 'Sulit bernapas, atau bibir, lidah, dan wajah membengkak',
    short: 'Sulit bernapas atau wajah bengkak',
  },
  {
    id: 'blisters_fever',
    label: 'Kulit melepuh atau mengelupas disertai demam, atau ada luka di mulut dan mata',
    short: 'Kulit melepuh dengan demam atau luka di mulut dan mata',
  },
  {
    id: 'drug_rash',
    label: 'Ruam menyebar di badan setelah minum obat baru',
    short: 'Ruam menyebar setelah minum obat baru',
  },
  {
    id: 'nonblanching',
    label: 'Ruam gelap yang tidak memudar saat ditekan gelas, dan badan terasa sangat sakit',
    short: 'Ruam tidak memudar saat ditekan, badan sangat sakit',
  },
  {
    id: 'infection',
    label: 'Kulit bengkak, panas, dan makin nyeri',
    short: 'Kulit bengkak, panas, dan makin nyeri',
  },
] as const;

export const SYMPTOMS = [
  { id: 'itch', label: 'Gatal' },
  { id: 'dryness', label: 'Kering atau mengelupas' },
  { id: 'redness', label: 'Kemerahan atau ruam' },
  { id: 'breakouts', label: 'Jerawat atau bintil' },
  { id: 'pain', label: 'Nyeri atau perih' },
  { id: 'discoloration', label: 'Bercak lebih gelap atau lebih terang' },
  { id: 'nails', label: 'Kuku berubah' },
  { id: 'changing_mole', label: 'Tahi lalat berubah' },
  { id: 'acral', label: 'Bercak atau garis gelap baru di telapak atau kuku' },
  { id: 'nonhealing', label: 'Luka tidak kunjung sembuh' },
] as const;

export const AREAS = [
  { id: 'scalp', label: 'Kulit kepala' },
  { id: 'face', label: 'Wajah' },
  { id: 'neck', label: 'Leher' },
  { id: 'torso', label: 'Dada dan perut' },
  { id: 'back', label: 'Punggung' },
  { id: 'arms', label: 'Lengan' },
  { id: 'hands', label: 'Tangan' },
  { id: 'legs', label: 'Tungkai' },
  { id: 'feet', label: 'Kaki' },
] as const;

export const DURATIONS = [
  { id: 'days', label: 'Beberapa hari' },
  { id: 'weeks', label: 'Beberapa minggu' },
  { id: 'months', label: 'Lebih dari sebulan' },
  { id: 'unknown', label: 'Tidak ingat' },
] as const;

export type Answers = {
  danger: string[];
  symptoms: string[];
  area: string;
  duration: string;
  severity: number;
};

export type Guidance = {
  level: Level;
  title: string;
  summary: string;
  reasons: string[];
  doNow: string[];
  avoid: string[];
  watch: string[];
};

const TWO_WEEKS = 'Tidak membaik dalam dua minggu, atau terus kambuh.';
const EMERGENCY = ['breathing', 'blisters_fever', 'drug_rash', 'nonblanching'];
/** These go to a dermatologist, and no photo can talk anyone out of it. */
export const REVIEW = ['changing_mole', 'acral', 'nonhealing'];

const CARE: Record<string, { doNow: string[]; avoid: string[] }> = {
  itch: {
    doNow: ['Tepuk kulit atau tempelkan kain lembap yang dingin saat gatal muncul.'],
    avoid: ['Menggaruk, memakai baju ketat, dan mandi terlalu lama.'],
  },
  dryness: {
    doNow: ['Oleskan pelembap tanpa pewangi secara teratur, terutama setelah mandi.'],
    avoid: ['Air panas dan sabun yang membuat kulit terasa tertarik.'],
  },
  redness: {
    doNow: ['Hentikan produk yang baru dipakai dan catat kapan ruam muncul.'],
    avoid: ['Mencoba beberapa krim baru sekaligus.'],
  },
  breakouts: {
    doNow: ['Cuci dengan pembersih lembut, paling banyak dua kali sehari.'],
    avoid: ['Memencet bintil. Kulit bisa terluka dan berbekas.'],
  },
  pain: {
    doNow: ['Lindungi area yang nyeri dari gesekan dan tekanan.'],
    avoid: ['Mengoleskan bahan aktif atau eksfoliator pada kulit yang perih.'],
  },
  discoloration: {
    doNow: ['Foto bercak dengan cahaya yang sama dan lindungi dari matahari.'],
    avoid: ['Krim pencerah yang kandungannya tidak jelas.'],
  },
  nails: {
    doNow: ['Jaga kuku tetap pendek dan kering.'],
    avoid: ['Mencongkel bagian bawah kuku atau menutupinya dengan cat kuku.'],
  },
};

const label = (id: string) =>
  [...DANGER.map((d) => ({ id: d.id as string, label: d.short })), ...SYMPTOMS].find(
    (s) => s.id === id,
  )?.label ?? id;

export function describe(answers: Answers) {
  return [...answers.danger, ...answers.symptoms].map(label);
}
export function areaLabel(id: string) {
  return AREAS.find((a) => a.id === id)?.label ?? 'Belum dipilih';
}
export function durationLabel(id: string) {
  return DURATIONS.find((d) => d.id === id)?.label ?? 'Belum dipilih';
}

export function assess(a: Answers): Guidance {
  const emergency = a.danger.filter((id) => EMERGENCY.includes(id));
  if (emergency.length)
    return {
      level: 'urgent',
      title: 'Pergi ke IGD sekarang',
      summary:
        'Tanda yang kamu pilih bisa memburuk dengan cepat. Telepon 119 atau minta seseorang mengantarmu ke IGD terdekat.',
      reasons: emergency.map(label),
      doNow: [
        'Telepon 119 atau berangkat ke IGD terdekat bersama orang lain.',
        'Bawa semua obat dan suplemen yang diminum beberapa minggu terakhir.',
        'Catat jam mulai munculnya gejala.',
      ],
      avoid: ['Menyetir sendiri.', 'Menunggu gejala reda atau mencoba obat oles lebih dulu.'],
      watch: [],
    };
  if (a.danger.includes('infection'))
    return {
      level: 'today',
      title: 'Periksakan ke dokter hari ini',
      summary:
        'Kulit yang bengkak, panas, dan makin nyeri bisa menandakan infeksi. Pengobatan sejak awal mencegahnya bertambah parah.',
      reasons: [label('infection')],
      doNow: [
        'Datang ke klinik, puskesmas, atau dokter hari ini.',
        'Tandai batas area yang merah atau bengkak agar penyebarannya terlihat.',
      ],
      avoid: ['Memijat, memencet, atau mengompres panas area tersebut.'],
      watch: [
        'Muncul demam, menggigil, atau kebingungan.',
        'Area bengkak meluas cepat atau mengenai sekitar mata.',
      ],
    };

  const doNow = a.symptoms.flatMap((s) => CARE[s]?.doNow ?? []);
  const avoid = a.symptoms.flatMap((s) => CARE[s]?.avoid ?? []);
  const watch = [
    'Kulit menjadi bengkak, panas, dan makin nyeri. Periksakan hari itu juga.',
    'Kulit melepuh disertai demam, atau sulit bernapas. Langsung ke IGD.',
  ];
  const review = a.symptoms.filter((s) => REVIEW.includes(s));
  if (review.length)
    return {
      level: 'review',
      title: 'Buat janji dengan dokter kulit',
      summary:
        'Perubahan ini perlu dilihat langsung, biasanya dengan dermatoskop. Foto dan aplikasi tidak bisa memastikan penyebabnya.',
      reasons: review.map(label),
      doNow: [
        'Buat janji dalam waktu dekat, jangan menunggu sampai terasa sakit.',
        'Foto area tersebut hari ini dengan koin atau penggaris di sebelahnya.',
        'Siapkan foto lama bila ada, agar perubahannya terlihat.',
        ...doNow,
      ],
      avoid: ['Mencongkel, memotong, atau mengoleskan obat penghilang tahi lalat.', ...avoid],
      watch: ['Berdarah, berkerak, atau membesar dalam hitungan minggu.', ...watch],
    };

  const reasons = [
    a.severity >= 7 && 'Keluhannya sangat mengganggu',
    a.duration === 'months' && 'Sudah berlangsung lebih dari sebulan',
    a.symptoms.includes('pain') && 'Terasa nyeri atau perih',
    a.symptoms.includes('discoloration') && 'Perubahan warna sulit dibedakan sendiri',
    a.symptoms.includes('nails') && 'Perubahan kuku punya beberapa penyebab yang mirip',
  ].filter((r): r is string => !!r);
  if (reasons.length)
    return {
      level: 'consult',
      title: 'Rencanakan konsultasi',
      summary:
        'Tidak ada tanda bahaya yang kamu pilih, tetapi keluhan ini sebaiknya dilihat dokter. Sambil menunggu, lakukan perawatan di bawah.',
      reasons,
      doNow: [...doNow, 'Catat perubahannya di jurnal untuk dibawa saat konsultasi.'],
      avoid,
      watch,
    };
  return {
    level: 'selfcare',
    title: 'Rawat di rumah dan pantau',
    summary:
      'Tidak ada tanda bahaya yang kamu pilih. Coba perawatan sederhana selama dua minggu, lalu nilai lagi.',
    reasons: ['Dari jawabanmu, tidak ada alasan untuk segera ke dokter'],
    doNow: [...doNow, 'Catat kondisinya setiap beberapa hari di jurnal.'],
    avoid,
    watch: [TWO_WEEKS, ...watch],
  };
}

const ORDER: Level[] = ['selfcare', 'consult', 'review', 'today', 'urgent'];
/** A photo can raise the recommendation. It can never lower it. */
export function withPhoto(guidance: Guidance, needsReview: boolean): Guidance {
  if (!needsReview || ORDER.indexOf(guidance.level) >= ORDER.indexOf('review')) return guidance;
  return {
    ...guidance,
    level: 'review',
    title: 'Buat janji dengan dokter kulit',
    summary:
      'Pola pada fotomu menyerupai kategori yang harus diperiksa langsung. Ini bukan diagnosis, dan modelnya bisa keliru.',
    // Home-care reasons and "wait two weeks" would contradict the raised level.
    reasons: [
      'Foto menyerupai kategori yang perlu diperiksa langsung',
      ...(guidance.level === 'selfcare' ? [] : guidance.reasons),
    ],
    watch: guidance.watch.filter((item) => item !== TWO_WEEKS),
    doNow: ['Buat janji dengan dokter kulit dalam waktu dekat.', ...guidance.doNow],
  };
}

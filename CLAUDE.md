# DermaScan

Platform kesehatan kulit berbahasa Indonesia untuk orang dewasa: periksa keluhan, cek foto di perangkat,
model riset opsional untuk foto dermatoskop, panduan bersumber, jurnal, dan halaman kinerja model yang jujur.
Bukan alat diagnosis.

## Aturan git

- Commit dan PR atas nama pemilik repo saja. Jangan pernah menambahkan `Co-Authored-By`, "Generated with",
  atau atribusi AI lain di commit, PR, maupun kode. `.claude/settings.json` sudah mematikannya.
- Kerja di branch, bukan langsung di `main`. Push, PR, dan merge hanya bila diminta.
- Jangan commit `.env`, `data/`, `models/*`, atau foto orang. `.env` berisi kunci lama yang tidak dipakai lagi.

## Peta kode

| Bagian | Tempat |
| --- | --- |
| Aturan saran gejala (berjalan di browser) | `web/src/triage.ts` |
| Pemeriksaan kualitas dan pengiriman foto | `web/src/photo.ts`, batasnya di `content/photo-rules.json` |
| Halaman | `web/src/pages/` |
| Kulit prosedural dan lensa | `web/src/skin/`, `components/SkinHero.tsx`, `components/Skin.tsx` |
| Kontrol bersama: pilihan, segmen, slider, dialog | `components/Controls.tsx`, `components/ui.tsx` |
| Token warna, huruf, tata letak (Material 3) | `web/src/styles.css` |
| Logo dan ikon | `components/Brand.tsx`, `docs/brand/`, `web/public/`, ikon di `components/icons.ts` |
| Isi panduan | `content/education.json` |
| Data, pelatihan, dan evaluasi model | `training/`; hasilnya `models/dermoscopy.onnx` dan `.json` |
| Angka kinerja model | `content/model-report.json`, dari `python -m training.evaluate --write` |
| API (satu endpoint inti, `POST /api/v1/photo`) | `deployment/api/main.py`, `src/dermascan/` |
| Model pertama dan bukti kebocorannya, tidak dipakai aplikasi | `research/original-model/` |

## Keputusan yang tidak boleh berubah diam-diam

1. Jawaban gejala tidak dikirim ke server. Hanya foto, setelah persetujuan, dan server tidak menyimpannya.
   Foto juga tidak dikirim bila model mati atau fotonya bukan dari dermatoskop, karena tidak ada gunanya.
2. Tanda bahaya diperiksa lebih dulu dan mengalahkan jawaban lain.
3. Foto hanya boleh menaikkan tingkat saran, tidak pernah menurunkannya.
4. Tahi lalat yang berubah, bercak gelap baru di telapak atau kuku, dan luka yang tidak sembuh langsung ke
   dokter kulit, tanpa langkah foto.
5. Model riset mati secara bawaan. Skor selalu disebut kemiripan, bukan peluang penyakit.
6. Tidak ada LLM atau layanan pihak ketiga yang menerima data pengguna.
7. Setiap klaim medis punya sumber publik di `education.json`. Buka sumbernya sebelum menulis atau mengubah.
   Isi dan aturan belum ditinjau dokter, dan antarmuka harus tetap mengatakannya.

## Perintah

PowerShell, dari root repo. Port 8000 kadang dipakai proyek lain di komputer ini: jangan hentikan prosesnya,
pakai port lain dan setel `DERMASCAN_API`.

```powershell
.\.venv\Scripts\python.exe -m uvicorn deployment.api.main:app --port 8010 --no-access-log
$env:DERMASCAN_API = 'http://127.0.0.1:8010'; npm --prefix web run dev
```

Model riset: taruh `dermoscopy.onnx` dan `dermoscopy.json` di `models/`, lalu setel `ENABLE_MODEL=true`. API tidak
butuh TensorFlow. Hanya pelatihan yang butuh `requirements-ml.txt`:

```powershell
python -m training.data; python -m training.train; python -m training.evaluate --write; python -m training.leakage; python -m training.charts
```

Aturan pelatihan: semua foto satu lesi berada di sisi yang sama, ambang dan suhu dipilih di validasi, dan set uji
resmi hanya dibaca oleh `training.evaluate`. Jangan memilih model berdasarkan angka set uji.

Sebelum commit, semuanya harus lolos:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
npm --prefix web run format:check
npm --prefix web run build
npm --prefix web test
```

## Cara kerja

1. Baca kode terkait dan `docs/DESIGN.md` sebelum mengubah tampilan.
2. Perubahan aturan saran: tulis kasusnya di `web/tests/triage.spec.ts` dulu.
3. Perubahan alur: jalankan di browser sungguhan pada lebar 390 dan 1280, lihat hasilnya, lalu perbarui
   `web/tests/app.spec.ts`.
4. Batas foto hanya diubah di `content/photo-rules.json`, karena browser dan server memakainya bersama.
5. Perubahan pada endpoint: samakan `deployment/web/nginx.conf`, `web/src/photo.ts`, dan CI.
6. Laporkan apa adanya: apa yang diuji, apa yang gagal, apa yang belum dicek.

## Gaya teks antarmuka

Bahasa Indonesia sehari-hari, sapaan "kamu", kalimat pendek, huruf kapital hanya di awal kalimat. Tombol menyebut
hasilnya ("Simpan catatan"). Pesan galat menyebut cara memperbaikinya. Tanpa jargon, tanpa janji medis.
README dan `docs/` berbahasa Inggris.

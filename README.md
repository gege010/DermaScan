<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/lockup-white.svg">
    <img src="docs/brand/lockup.svg" alt="DermaScan" width="300">
  </picture>
</p>

<p align="center">
  <strong>Notice a change in your skin. Know what to do next.</strong><br>
  A skin health app in Indonesian, with a lesion classifier that is honest about its limits.
</p>

<p align="center">
  <a href="#the-86-that-was-not-real">The finding</a> ·
  <a href="#the-model-today">Results</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="docs/MODEL_CARD.md">Model card</a> ·
  <a href="docs/DECISIONS.md">Decisions</a>
</p>

<p align="center">
  <a href="https://github.com/gege010/DermaScan/actions/workflows/ci.yml"><img src="https://github.com/gege010/DermaScan/actions/workflows/ci.yml/badge.svg?branch=main" alt="Tests"></a>
</p>

<img src="docs/images/showcase.webp" alt="DermaScan on a desktop, with a lens over a mole, and on a phone, advising a visit to a dermatologist" width="100%">

> [!IMPORTANT]
> DermaScan is an education and research project. It does not diagnose, and no clinician has reviewed its advice or its model.

## The 86% that was not real

The first model scored 86% accuracy. That looked finished, until an audit found that **93.5% of its phone test photos had a copy in the training set**. The model had partly memorised the answers, and it still recognised only 34% of melanomas.

So the mistake was measured. The same classifier was scored on photos split at random, on photos split by lesion, and on the official test set:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/leakage-dark.svg">
  <img src="docs/images/leakage.svg" alt="Balanced accuracy of one classifier: 68% with a random photo split, 61% with a split by lesion, 56% on the official test set" width="600">
</picture>

A random split makes the model look better than it is. The old model was removed, and a new one was trained with every photo of a lesion on the same side of the split.

## The model today

An EfficientNetB0 fine-tuned on [HAM10000](https://doi.org/10.1038/sdata.2018.161), scored on the 1,512 photos of the official ISIC 2018 test set.

| Measure | Result | 95% interval |
| --- | --- | --- |
| Melanomas flagged for a dermatologist | **95.3%** | 91.8% to 98.2% |
| Harmless lesions not flagged | **64.6%** | 62.0% to 66.9% |
| Melanoma against everything else (AUC) | **0.923** | 0.905 to 0.941 |
| Balanced accuracy over 7 lesion types | **64.6%** | 60.3% to 68.9% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/recall-dark.svg">
  <img src="docs/images/recall.svg" alt="Share of each lesion type recognised, with 95% intervals. Common moles are recognised most often and actinic keratoses least often" width="600">
</picture>

**What it cannot do yet.** About 5 of 100 melanomas are still missed. The model only knows dermatoscope photos, and those came from Austria and Australia, so its performance on Indonesian skin is unknown. That is why it is off by default, and why the app shows these numbers to its users.

The test set was checked too. Four of its photos show a lesion from the training photos, and leaving them out lowers balanced accuracy by 0.2 points and does not change the share of melanomas flagged. The [model card](docs/MODEL_CARD.md) has the full results.

## The app

<img src="docs/images/tour.webp" alt="Four phone screens: choosing a body area, advice to see a dermatologist, a guide about dark marks on palms and nails, and the skin journal" width="100%">

- **Check a complaint.** Danger signs come first, then body area, symptoms and duration. The advice comes with its reasons.
- **Check a photo.** Light, sharpness and size are measured on the device.
- **Read guides.** 14 short guides, each linked to its NHS, American Academy of Dermatology or DermNet source.
- **Keep a journal.** Follow severity over time, then print it for a doctor.

After you [run the app locally](#run-it), open [the fictional example report](http://127.0.0.1:8080/contoh) to explore the advice without entering symptoms or uploading a photo.

### Private by design

Answers and journal entries never leave the browser. A photo is uploaded only when all three conditions hold, and it is never stored.

```mermaid
flowchart LR
  A[Symptoms] --> B[Rules in the browser] --> F[Advice]
  C[Photo] --> D[Quality check<br>on the device]
  D --> E{Model on,<br>dermatoscope photo,<br>and consent?}
  E -- no --> G[Stays on the device]
  E -- yes --> H[API with ONNX model] -- can only raise --> F
```

## Run it

```sh
docker compose up --build --wait
```

Open http://127.0.0.1:8080. The research model stays off, and everything else works.

<details>
<summary><strong>Turn the research model on</strong></summary>

Download the two files of the [model-v1 release](https://github.com/gege010/DermaScan/releases/tag/model-v1) into `models/`, then start the app with the model on:

```sh
curl -L -o models/dermoscopy.onnx https://github.com/gege010/DermaScan/releases/download/model-v1/dermoscopy.onnx
curl -L -o models/dermoscopy.json https://github.com/gege010/DermaScan/releases/download/model-v1/dermoscopy.json
ENABLE_MODEL=true docker compose up --build --wait
```

The model is for research and noncommercial use, and only for dermatoscope photos.

</details>

<details>
<summary><strong>Train the model yourself</strong></summary>

It takes about an hour on a 4-core CPU. The first command downloads 3.2 GB from the ISIC archive.

```sh
pip install -r requirements-ml.txt
python -m training.data            # download HAM10000 and split it by lesion
python -m training.leakage         # the split experiment
python -m training.train           # fine-tune and export models/dermoscopy.onnx
python -m training.twins           # look for training lesions in the test set
python -m training.evaluate        # score the exported file on the official test set
```

Then start the app with the model on:

```sh
ENABLE_MODEL=true docker compose up --build --wait
```

</details>

<details>
<summary><strong>Develop without Docker</strong></summary>

Use Python 3.11 and Node.js 22.12 or newer. Start the API in one terminal:

```sh
python -m venv .venv
source .venv/bin/activate   # PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m uvicorn deployment.api.main:app --port 8000 --no-access-log
```

Start the web app in another, then open http://127.0.0.1:5173:

```sh
cd web
npm ci
npm run dev
```

If the API uses another port, set `DERMASCAN_API`, for example `http://127.0.0.1:8010`. To turn the model on, put `dermoscopy.onnx` and `dermoscopy.json` in `models/` and set `ENABLE_MODEL=true` for the API.

</details>

<details>
<summary><strong>Test it</strong></summary>

```sh
python -m pytest -q
cd web
npm run format:check
npm run build
npx playwright install chromium
npm test
```

The browser tests cover every flow on desktop and phone sizes, upload failures, WCAG 2.2 AA rules and layouts from 320 to 1440 px. The Python tests cover the API, the split by lesion and the metrics. `npm run screens` captures the app for this page.

</details>

## Built with

| Part | Technology |
| --- | --- |
| Model | TensorFlow for training, ONNX Runtime for serving |
| API | FastAPI, Pillow |
| Web app | React 19, TypeScript, Vite, WebGL |
| Design | [Material Design 3](docs/DESIGN.md) with its own logo, colour and type |
| Delivery | [Docker Compose, nginx](docs/DEPLOYMENT.md), GitHub Actions |

## Credits

Made and maintained by [@gege010](https://github.com/gege010). Found a problem? [Open an issue](https://github.com/gege010/DermaScan/issues), and please do not attach photos of real people.

HAM10000 is by the ViDIR Group, Medical University of Vienna ([Tschandl et al., 2018](https://doi.org/10.1038/sdata.2018.161)), under CC BY-NC 4.0, so models trained on it are for noncommercial use only. The challenge and its test set are described in [Codella et al., 2019](https://arxiv.org/abs/1902.03368).

<img src="docs/brand/lockup.svg" alt="DermaScan" width="280">

[![Verify DermaScan](https://github.com/gege010/DermaScan/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gege010/DermaScan/actions/workflows/ci.yml)

DermaScan helps Indonesian-speaking adults decide what to do about a skin problem: care for it at home, plan a visit, or get help now. Behind it is a skin lesion classifier that was rebuilt after its first version turned out to be too good to be true.

![DermaScan home page: the logo as a window onto illustrated skin, with a lens over a mole](docs/images/home.jpg)

> DermaScan is an education and research project. It does not diagnose, and neither its advice nor its model has been reviewed by a clinician.

## The model, and the mistake behind it

The first model reported 86% accuracy over 16 labels. An audit found that **93.5% of its phone test photos had a copy in the training set**, and it recognised only 34% of melanomas. It was removed, and the cause was measured: on the same photos and with the same classifier, a random split flatters the result, while a split by lesion comes closer to the score on lesions the model has never seen.

![Balanced accuracy of one classifier: 68% with a random photo split, 61% with a split by lesion, 56% on the official test set](docs/images/leakage.svg)

The current model is an EfficientNetB0 fine-tuned on [HAM10000](https://doi.org/10.1038/sdata.2018.161), with every photo of a lesion on the same side of the split. It was scored on the 1,512 photos of the official ISIC 2018 test set. That set was checked too: four of its photos turned out to show a lesion from the training photos, and leaving them out changes no figure in this table by more than 0.2 points:

| Measure | Result | 95% interval |
| --- | --- | --- |
| Balanced accuracy over 7 lesion types | 65.7% | 61.6% to 70.0% |
| Melanoma against everything else (AUC) | 0.926 | 0.907 to 0.943 |
| Melanomas flagged for a dermatologist | 95.3% | 91.8% to 98.2% |
| Harmless lesions not flagged | 66.0% | 63.2% to 68.3% |

![Share of each lesion type recognised, with 95% intervals](docs/images/recall.svg)

At that cut-off about 5 of 100 melanomas are still missed and a third of harmless lesions are flagged. The photos come from Austria and Australia, so performance on Indonesian skin is unknown. That is why the model is off by default and the app shows these numbers to its users. The [model card](docs/MODEL_CARD.md) has the full results and limits.

Reproduce it, on a CPU, in about an hour:

```sh
pip install -r requirements-ml.txt
python -m training.data            # downloads HAM10000 from the ISIC archive, 3.2 GB
python -m training.leakage         # the split experiment
python -m training.train           # fine-tunes and exports models/dermoscopy.onnx
python -m training.twins           # looks for training lesions in the test set
python -m training.evaluate        # scores the exported file on the official test set
```

## What the app does

- **Check a complaint.** Danger signs come first. Then the user picks a body area, symptoms, duration and severity, and gets advice with the reasons behind it. The rules run in the browser, so the answers are never uploaded.
- **Check a photo.** Light, sharpness and size are measured on the device. A photo is uploaded only if the model is on, the photo came from a dermatoscope and the user agrees. The result can raise the advice but never lower it.
- **Read guides.** 14 short guides in Indonesian, each linked to its NHS, American Academy of Dermatology or DermNet source.
- **Keep a journal.** Record severity over time, see it as a chart, then print or export it for a doctor. Entries stay in the browser.

| Check | Result | Guides |
| --- | --- | --- |
| ![Complaint step with a body map](docs/images/check.png) | ![Advice with reasons](docs/images/result.png) | ![Guide library](docs/images/guides.jpg) |

## Run it

With Docker:

```sh
docker compose up --build --wait
```

Open http://127.0.0.1:8080.

For development, use Python 3.11 and Node.js 22.12 or newer. Start the API in one terminal:

```sh
python -m venv .venv
source .venv/bin/activate   # PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m uvicorn deployment.api.main:app --port 8000 --no-access-log
```

Start the web app in another:

```sh
cd web
npm ci
npm run dev
```

Open http://127.0.0.1:5173. If the API uses another port, set `DERMASCAN_API`, for example `http://127.0.0.1:8010`. Without the API, everything works except the research model.

### Turn on the research model

Put `dermoscopy.onnx` and `dermoscopy.json` in `models/`, then start the API with `ENABLE_MODEL=true`. With Docker: `ENABLE_MODEL=true docker compose up --build --wait`. Trained files are not in this repository; the commands above make them.

## Test it

```sh
python -m pytest -q
cd web
npm run format:check
npm run build
npx playwright install chromium
npm test
```

The browser tests cover every flow on desktop and phone sizes, upload failures, WCAG 2.2 AA rules and layouts from 320 to 1440 px. They use a synthetic image and mocked photo responses. The Python tests cover the API, the split by lesion and the metrics.

## How it is built

| Part | Technology |
| --- | --- |
| Web app | React 19, TypeScript, Vite, WebGL for the skin |
| Design | Material Design 3 with its own colour, type, shape and logo |
| Model | TensorFlow for training, ONNX Runtime for serving |
| API | FastAPI, Pillow |
| Delivery | Docker Compose, nginx, GitHub Actions |

More detail: [decisions](docs/DECISIONS.md), [design](docs/DESIGN.md), [model card](docs/MODEL_CARD.md), [deployment](docs/DEPLOYMENT.md).

## Contributing

Maintained by [@gege010](https://github.com/gege010). To report a problem, [open an issue](https://github.com/gege010/DermaScan/issues) with the steps, what you expected and your browser version. Please do not attach photos of real people.

HAM10000 is by the ViDIR Group, Medical University of Vienna ([Tschandl et al., 2018](https://doi.org/10.1038/sdata.2018.161)), under CC BY-NC 4.0. Models trained on it are for noncommercial use only. The challenge and its test set are described in [Codella et al., 2019](https://arxiv.org/abs/1902.03368).

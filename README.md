<img src="docs/brand/lockup.svg" alt="DermaScan" width="280">

[![Verify DermaScan](https://github.com/gege010/DermaScan/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gege010/DermaScan/actions/workflows/ci.yml)

DermaScan helps Indonesian-speaking adults decide what to do about a skin problem: care for it at home, plan a visit, or get help now.

![DermaScan home page: the logo as a window onto illustrated skin, with a lens over a mole](docs/images/home.jpg)

> DermaScan is an education and research project. It does not diagnose, and neither its advice nor its model has been reviewed by a clinician.

## What it does

- **Check a complaint.** Danger signs come first. Then the user picks a body area, symptoms, duration and severity, and gets advice with the reasons behind it. The rules run in the browser, so the answers are never uploaded.
- **Add a photo, if wanted.** The app checks light, sharpness and size before upload. With the research model on, it also shows the three most similar dataset labels and a Grad-CAM map of the areas the model looked at. A photo can raise the advice but never lower it.
- **Read guides.** 13 short guides in Indonesian, each linked to its NHS, American Academy of Dermatology or DermNet source.
- **Keep a journal.** Record severity over time, see it as a chart, then print or export it for a doctor. Entries stay in the browser.
- **See how far to trust the model.** The app publishes the results for every label, including the leakage that inflates them.

| Check | Result | Guides |
| --- | --- | --- |
| ![Complaint step with a body map](docs/images/check.png) | ![Advice with reasons](docs/images/result.png) | ![Guide library](docs/images/guides.jpg) |

## An honest look at the model

The original EfficientNetB3 classifier reported 86% accuracy over 16 labels. An audit showed that **93.5% of its consumer test photos had a copy in the training set**, and it recognised only 34% of melanomas. The model is therefore off by default, and the app shows these numbers to users. The [model card](docs/MODEL_CARD.md) has the details, and `scripts/audit_split.py` reproduces the audit if you have the dataset.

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

Open http://127.0.0.1:5173. If the API uses another port, set `DERMASCAN_API`, for example `http://127.0.0.1:8010`. Everything except the photo check works without the API.

### Turn on the research model

The trained files are not in this repository. Put `skin_model_best.keras` and `class_names.json` in `models/`, install `requirements-ml.txt`, and start the API with `ENABLE_LEGACY_MODEL=true`.

## Test it

```sh
python -m pytest -q
cd web
npm run format:check
npm run build
npx playwright install chromium
npm test
```

The browser tests cover every flow on desktop and phone sizes, upload failures, WCAG 2.2 AA rules and layouts from 320 to 1440 px. They use a synthetic image and mocked photo responses, and say nothing about medical accuracy.

## How it is built

| Part | Technology |
| --- | --- |
| Web app | React 19, TypeScript, Vite, WebGL for the skin |
| Design | Material Design 3 with its own colour, type, shape and logo |
| API | FastAPI, Pillow, optional TensorFlow |
| Delivery | Docker Compose, nginx, GitHub Actions |

More detail: [design](docs/DESIGN.md), [model card](docs/MODEL_CARD.md), [deployment](docs/DEPLOYMENT.md).

## Contributing

Maintained by [@gege010](https://github.com/gege010). To report a problem, [open an issue](https://github.com/gege010/DermaScan/issues) with the steps, what you expected and your browser version. Please do not attach photos of real people.

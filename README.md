# DermaScan

[![Verify DermaScan](https://github.com/gege010/DermaScan/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gege010/DermaScan/actions/workflows/ci.yml)

DermaScan helps Indonesian-speaking adults understand and track skin concerns. Users can describe symptoms, add an optional photo, read dermatology guides with links to their sources, and keep a journal of changes to discuss at a medical appointment.

## Try the one-click demo

Start the frontend with Node.js and npm from the repository root.

```sh
cd web
npm ci
npm run dev
```

Open [Home](http://127.0.0.1:5173/) and select **Coba simulasi**. One click opens **Hasil simulasi**, a fictional case of dry, itchy skin with suggested next steps. The example runs entirely in the browser without an account, personal photo, API server, model or production credentials. It leaves your journal and assessment draft untouched.

For the regular flow, start the [full app](#quick-start-with-docker) and choose **Mulai kenali kulit** on Home.

## Why an interactive atlas?

Visitors previously had to work through the assessment before they could see what a result offered. That made a personal photo a steep price for simply exploring the product. The demo now shows the limits of the guidance up front.

A handbook layout made articles easy to browse but gave the assessment less prominence. A question-by-question wizard added steps when reviewing symptoms. The atlas keeps the skin illustration beside the main action and lets readers explore each layer with a segmented control. The assessment uses the same idea for keyboard navigation between sections, so users can revisit symptoms and check what they are about to send.

Priority symptoms show guidance locally and skip the photo. A rejected replacement clears the previous image. Changing the photo or submission scope resets consent, and an incomplete response lets users retry without retyping their answers.

### Home and assessment before and after

These Chromium captures document the atlas redesign before the demo link was added. Both viewport widths use a height of 900 px and reduced motion.

| Screen | Before | After |
| --- | --- | --- |
| Home 1440 px | ![Home 1440 before](docs/images/audit/before1440.png) | ![Home 1440 after](docs/images/audit/after1440.png) |
| Home 390 px | ![Home 390 before](docs/images/audit/before390.png) | ![Home 390 after](docs/images/audit/after390.png) |
| Assessment 1440 px | ![Assessment 1440 before](docs/images/audit/before1440analisis.png) | ![Assessment 1440 after](docs/images/audit/after1440analisis.png) |
| Assessment 390 px | ![Assessment 390 before](docs/images/audit/before390analisis.png) | ![Assessment 390 after](docs/images/audit/after390analisis.png) |

## Features and privacy

- **Symptom assessment.** The app prioritizes guidance for serious symptoms and explains when it cannot assess a photo. Education mode runs without a model, TensorFlow, or API keys.
- **Skin atlas and guides.** Explore three layers of the skin, search articles by topic, filter by category, and follow links to the original sources.
- **Personal journal.** Create, edit, export, and delete entries. Entries last for the current session by default. If you enable local storage, anyone using the same browser profile can read them.
- **Photo handling.** The API processes uploaded photos temporarily. It does not archive them or send them to external AI providers.

DermaScan is intended for education and research. The optional model has not been validated for clinical diagnosis. For details on its training data, evaluation, and limitations, see the [model card](docs/MODEL_CARD.md).

## Quick start with Docker

Install Git and Docker with the Compose plugin, then run the following commands.

```sh
git clone https://github.com/gege010/DermaScan.git
cd DermaScan
docker compose up --build --wait
```

Open the [local app](http://127.0.0.1:8080). The default installation runs in education mode without additional configuration. If assessments fail to load, check the [API readiness endpoint](http://127.0.0.1:8080/ready) and run `docker compose logs api web`. To stop the app, run `docker compose down`.

## Local development

Use Python 3.11 and Node.js 22.12+ or 24 LTS. In the first terminal, create a Python environment from the repository root.

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then install the dependencies and start the API.

```sh
python -m pip install -r requirements-dev.txt
python -m uvicorn deployment.api.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

In a second terminal, start the React app from the repository root.

```sh
cd web
npm ci
npm run dev
```

Open the [development app](http://127.0.0.1:5173). Vite forwards API requests to port 8000. See the [example environment file](.env.example) for optional settings.

### Testing

Playwright runs in desktop Chromium and Chromium with an iPhone 13 viewport. The demo test checks the fictional result, absence of API calls, horizontal fit and return to an empty upload field. Regular assessment tests use synthetic uploads and mocked API responses to cover consent, loading, errors, retry and journal handoff. Other checks cover keyboard navigation, automated accessibility scans, search and storage controls. These tests do not establish clinical accuracy, physical device compatibility or screen reader usability.

With the Python environment active, run the backend tests from the repository root.

```sh
python -m pytest -q
```

Run the frontend checks from the `web/` directory.

```sh
npm run format:check
npm run build
npx playwright install chromium
npm test
```

Playwright starts its own test server on port 5180. Set `DERMASCAN_TEST_PORT` to a free port if needed. For test coverage and verification limits, see the [verification notes](docs/VERIFICATION.md).

## Documentation

| Topic | Resources |
| --- | --- |
| Deployment and reverse proxy | [Deployment guide](docs/DEPLOYMENT.md) |
| Model evaluation and experiments | [Model card](docs/MODEL_CARD.md) · [Training script](scripts/train_compact.py) |
| Product goals and user flows | [Product specification](PRODUCT.md) · [UX contract](UX-CONTRACT.md) |
| Interface design | [Design system](DESIGN.md) |

## Support and contributions

DermaScan is maintained by [@gege010](https://github.com/gege010). To report a problem, include the steps to reproduce it, what you expected to happen, and your browser or runtime version. Use synthetic data in examples and screenshots to protect personal health information. [Open a GitHub issue](https://github.com/gege010/DermaScan/issues).

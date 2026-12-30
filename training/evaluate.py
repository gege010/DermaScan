"""Score the exported model once on the official ISIC 2018 test set and write the report.

    python -m training.evaluate          # print the numbers
    python -m training.evaluate --write  # refresh content/model-report.json

It reads the same ONNX file that the API serves, not the training checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from training.data import CLASSES, ROOT, load
from training.metrics import (
    MALIGNANT,
    auc,
    calibration_error,
    interval,
    macro_f1,
    recalls,
    softmax,
)

REPORT = ROOT / "content" / "model-report.json"
TWINS = ROOT / "training" / "results" / "test_twins.json"
SOURCES = {
    "vidir_molemax": "Vienna",
    "vidir_modern": "Vienna",
    "vienna_dias": "Vienna",
    "rosendahl": "Queensland",
    "external": "Other clinics",
    "": "Not stated",
}


def run_onnx(path: Path, pixels: np.ndarray) -> np.ndarray:
    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate(
        [
            session.run(["logits"], {"pixels": pixels[i : i + 64].astype("float32")})[0]
            for i in range(0, len(pixels), 64)
        ]
    )


def with_interval(statistic, labels: np.ndarray) -> dict:
    everything = np.arange(len(labels))
    return {
        "value": round(float(statistic(everything)), 4),
        "ci95": interval(statistic, labels),
    }


def evaluate(logits: np.ndarray, labels: np.ndarray, sources: np.ndarray, meta: dict) -> dict:
    scores = softmax(logits / meta["temperature"])
    predicted = scores.argmax(axis=1)
    risk, malignant = scores[:, MALIGNANT].sum(axis=1), np.isin(labels, MALIGNANT)
    flagged = risk >= meta["review_threshold"]
    mel = CLASSES.index("mel")
    regions = np.array([SOURCES[s] for s in sources])

    def share(mask: np.ndarray):
        return lambda i: flagged[i][mask[i]].mean()

    confusion = np.zeros((len(CLASSES), len(CLASSES)), int)
    np.add.at(confusion, (labels, predicted), 1)
    return {
        "test_images": len(labels),
        "balanced_accuracy": with_interval(
            lambda i: recalls(predicted[i], labels[i]).mean(), labels
        ),
        "accuracy": with_interval(lambda i: (predicted[i] == labels[i]).mean(), labels),
        "macro_f1": with_interval(lambda i: macro_f1(predicted[i], labels[i]), labels),
        "melanoma_auc": with_interval(lambda i: auc(scores[i, mel], labels[i] == mel), labels),
        "malignant_auc": with_interval(lambda i: auc(risk[i], malignant[i]), labels),
        "review": {
            "threshold": meta["review_threshold"],
            "sensitivity": with_interval(share(malignant), labels),
            "melanoma_sensitivity": with_interval(share(labels == mel), labels),
            "specificity": {
                "value": round(float(1 - flagged[~malignant].mean()), 4),
                "ci95": interval(lambda i: 1 - flagged[i][~malignant[i]].mean(), labels),
            },
        },
        "calibration_error": {
            "before": round(calibration_error(softmax(logits), labels), 4),
            "after": round(calibration_error(scores, labels), 4),
        },
        "by_source": {
            region: {
                "test_images": int((regions == region).sum()),
                "accuracy": round(float((predicted == labels)[regions == region].mean()), 4),
                "malignant_auc": round(
                    auc(risk[regions == region], malignant[regions == region]), 4
                ),
            }
            for region in sorted(set(regions))
            if (regions == region).sum() >= 30
        },
        "classes": [
            {
                "code": code,
                "test_images": int((labels == c).sum()),
                "recall": round(float((predicted[labels == c] == c).mean()), 4),
                "ci95": interval(lambda i: (predicted[i][labels[i] == c] == c).mean(), labels),
                "precision": round(float((labels[predicted == c] == c).mean()), 4)
                if (predicted == c).any()
                else 0.0,
            }
            for c, code in enumerate(CLASSES)
        ],
        "confusion": confusion.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    meta = json.loads((args.models / "dermoscopy.json").read_text("utf-8"))
    data = load()
    logits = run_onnx(args.models / "dermoscopy.onnx", data["test_x"])
    twins = [t["test"] for t in json.loads(TWINS.read_text("utf-8"))["twins"]]
    clean = ~np.isin(data["test_name"], twins)
    result = {
        "architecture": meta["architecture"],
        "train_images": int((~data["train_is_val"]).sum()),
        "validation_images": int(data["train_is_val"].sum()),
        "lesions": int(len(set(data["train_lesion"]))),
        **evaluate(logits, data["test_y"], data["test_dataset"], meta),
    }
    without = evaluate(logits[clean], data["test_y"][clean], data["test_dataset"][clean], meta)
    result["without_twins"] = {
        "test_images": without["test_images"],
        "balanced_accuracy": without["balanced_accuracy"]["value"],
        "melanoma_sensitivity": without["review"]["melanoma_sensitivity"]["value"],
    }
    print(json.dumps(result, indent=2))
    if args.write:
        report = json.loads(REPORT.read_text("utf-8"))
        report["current"] = result
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")


if __name__ == "__main__":
    main()

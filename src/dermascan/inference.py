"""Optional research model: one ONNX file, read locally. No downloads at request time."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np

from .imaging import PreparedImage
from .labels import DISPLAY_NAMES

logger = logging.getLogger(__name__)


class ModelService:
    def __init__(self, directory: Path, enabled: bool = False):
        self.directory, self.enabled = directory, enabled
        self.session = None
        self.meta: dict = {}
        self.lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.session is not None

    def load(self) -> None:
        weights, manifest = (self.directory / f"dermoscopy.{x}" for x in ("onnx", "json"))
        if not (self.enabled and weights.exists() and manifest.exists()):
            return
        try:
            import onnxruntime

            meta = json.loads(manifest.read_text("utf-8"))
            if meta["schema_version"] != 2 or meta["domain"] != "dermoscopy":
                raise ValueError("Unsupported model manifest")
            if not set(meta["classes"]) <= set(DISPLAY_NAMES):
                raise ValueError("Unknown label in model manifest")
            if not set(meta["review_classes"]) <= set(meta["classes"]):
                raise ValueError("Unknown review label in model manifest")
            if not (0 < meta["review_threshold"] < 1 and meta["temperature"] > 0):
                raise ValueError("Invalid threshold or temperature")
            session = onnxruntime.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
            if session.get_outputs()[0].shape[-1] != len(meta["classes"]):
                raise ValueError("Model and label counts differ")
            self.session, self.meta = session, meta
        except Exception:
            logger.exception("Local model could not be initialized")

    def describe(self) -> dict:
        return {
            "available": self.available,
            "domain": self.meta.get("domain"),
            "clinical_validation": False,
            "class_count": len(self.meta.get("classes", [])),
        }

    def run(self, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.session is not None
        with self.lock:
            logits, maps = self.session.run(["logits", "maps"], {"pixels": pixels})
        return logits[0], maps[0]

    def predict(self, image: PreparedImage) -> dict:
        """The three closest labels, whether to see a dermatologist, and where it looked."""
        logits, maps = self.run(image.tensor())
        classes = self.meta["classes"]
        if logits.shape != (len(classes),) or not np.isfinite(logits).all():
            raise ValueError("Invalid model output")
        scaled = logits / self.meta["temperature"]
        scores = np.exp(scaled - scaled.max())
        scores /= scores.sum()
        order = np.argsort(scores)[::-1][:3]
        risk = sum(scores[classes.index(code)] for code in self.meta["review_classes"])
        return {
            "candidates": [
                {
                    "code": classes[i],
                    "name": DISPLAY_NAMES[classes[i]],
                    "score": round(float(scores[i]), 4),
                }
                for i in order
            ],
            # A review label in first place always counts, whatever the threshold says.
            "needs_review": bool(
                risk >= self.meta["review_threshold"]
                or classes[order[0]] in self.meta["review_classes"]
            ),
            "attention": activation(maps[..., order[0]]),
        }


def activation(grid: np.ndarray) -> list[list[float]] | None:
    """Class activation map as a coarse grid from 0 to 1; the browser draws it."""
    grid = np.maximum(grid, 0)
    peak = float(grid.max())
    if not np.isfinite(grid).all() or peak <= 0:
        return None
    return np.round(grid / peak, 3).tolist()

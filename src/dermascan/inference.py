"""Optional inference; no model download or external photo transfer at request time."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np

from .imaging import PreparedImage
from .labels import DISPLAY_NAMES

logger = logging.getLogger(__name__)
HAM_CLASSES = {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}


class ModelService:
    def __init__(self, directory: Path, enable_legacy: bool = False):
        self.directory, self.enable_legacy = directory, enable_legacy
        self.model = self.classifier = None
        self.classes: list[str] = []
        self.kind, self.domain, self.size = "unavailable", "clinical", (300, 300)
        self._cam = None
        self.lock = threading.Lock()

    def load(self) -> None:
        manifest = self.directory / "embedding_manifest.json"
        legacy = self.directory / "skin_model_best.keras"
        if not manifest.exists() and not (self.enable_legacy and legacy.exists()):
            return
        try:
            import tensorflow as tf

            if manifest.exists():
                import joblib

                meta = json.loads(manifest.read_text())
                if meta.get("schema_version") != 1 or meta.get("domain") not in {
                    "clinical",
                    "dermoscopy",
                }:
                    raise ValueError("Unsupported model manifest")
                self.classes, self.size, self.domain = (
                    meta["classes"],
                    tuple(meta["input_size"]),
                    meta["domain"],
                )
                if not self.classes or len(self.classes) != len(set(self.classes)):
                    raise ValueError("Invalid class metadata")
                self.model = tf.keras.models.load_model(
                    self.directory / "embedding_backbone.keras", compile=False
                )
                # Only trusted operator-created artifacts; never load uploaded joblib files.
                self.classifier = joblib.load(self.directory / "classifier.joblib")
                if list(self.classifier.classes_) != self.classes:
                    raise ValueError("Classifier label order mismatch")
                self.kind = "embedding-research"
            else:
                try:
                    self.model = tf.keras.models.load_model(legacy, compile=False)
                except (ValueError, TypeError):
                    import tf_keras

                    self.model = tf_keras.models.load_model(str(legacy), compile=False)
                self.classes = json.loads((self.directory / "class_names.json").read_text())
                if not isinstance(self.classes, list) or self.model.output_shape[-1] != len(
                    self.classes
                ):
                    raise ValueError("Model label order/shape mismatch")
                self.size = tuple(self.model.input_shape[1:3])
                self.kind = "legacy-research"
        except Exception:
            logger.exception("Local model could not be initialized")
            self.model = self.classifier = None
            self.kind = "unavailable"

    def describe(self) -> dict:
        return {
            "available": self.model is not None,
            "mode": self.kind,
            "clinical_validation": False,
            "class_count": len(self.classes),
        }

    def predict(self, image: PreparedImage, image_kind: str) -> list[dict]:
        if self.model is None or (self.kind == "embedding-research" and image_kind != self.domain):
            return []
        with self.lock:
            output = np.asarray(self.model.predict(image.tensor(self.size), verbose=0))[0]
            if self.classifier is not None:
                output = self.classifier.predict_proba(output[None, :])[0]
        if (
            len(output) != len(self.classes)
            or not np.isfinite(output).all()
            or (output < 0).any()
            or not np.isclose(output.sum(), 1, atol=0.01)
        ):
            raise ValueError("Invalid class distribution")
        indices = np.argsort(output)[::-1][:3]
        if self.kind == "legacy-research":
            if (self.classes[int(indices[0])] in HAM_CLASSES) != (image_kind == "dermoscopy"):
                return []
        return [
            {
                "code": self.classes[int(i)],
                "name": DISPLAY_NAMES.get(self.classes[int(i)], self.classes[int(i)]),
                "score": round(float(output[i]), 4),
            }
            for i in indices
        ]

    def attention(self, image: PreparedImage, code: str) -> list[list[float]] | None:
        """Grad-CAM (Selvaraju et al., 2017) as a coarse grid; the client draws it."""
        if self.kind != "legacy-research" or code not in self.classes:
            return None
        import tensorflow as tf

        with self.lock:
            if self._cam is None:
                layer = next(x for x in reversed(self.model.layers) if len(x.output.shape) == 4)
                self._cam = type(self.model)(
                    inputs=self.model.inputs, outputs=[layer.output, self.model.output]
                )
            with tf.GradientTape() as tape:
                features, scores = self._cam(tf.constant(image.tensor(self.size)), training=False)
                # Log keeps the gradient alive when softmax saturates near 1.
                target = tf.math.log(scores[:, self.classes.index(code)] + 1e-7)
            gradient = tape.gradient(target, features)
            weights = tf.reduce_mean(gradient, axis=(0, 1, 2))
            grid = tf.nn.relu(tf.reduce_sum(features[0] * weights, axis=-1)).numpy()
        # Same-padding makes the four corner cells spike on unrelated photos.
        inner = grid[1:-1, 1:-1].max()
        grid[[0, 0, -1, -1], [0, -1, 0, -1]] = grid[[0, 0, -1, -1], [0, -1, 0, -1]].clip(
            max=inner / 4
        )
        peak = float(grid.max())
        if not np.isfinite(grid).all() or peak <= 0:
            return None
        return np.round(grid / peak, 3).tolist()

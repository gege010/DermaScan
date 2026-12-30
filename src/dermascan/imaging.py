"""One image contract for the API and training. Pixels stay in [0,255]."""

from __future__ import annotations

import io
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Shared with the browser so the instant check and the server check agree.
RULES = json.loads(
    (Path(__file__).resolve().parents[2] / "content" / "photo-rules.json").read_text("utf-8")
)
MAX_BYTES = RULES["max_bytes"]
MAX_PIXELS = RULES["max_pixels"]
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
INPUT_SIZE = (224, 224)


def model_input(image: Image.Image) -> np.ndarray:
    """The one resize used for training and serving: uint8 RGB, smoothed while shrinking."""
    return np.asarray(image.convert("RGB").resize(INPUT_SIZE, Image.Resampling.BICUBIC))


@dataclass
class PreparedImage:
    pixels: np.ndarray
    width: int
    height: int
    issues: list[str]

    def tensor(self) -> np.ndarray:
        """One photo as the model expects it, pixels in [0, 255]."""
        return model_input(Image.fromarray(self.pixels)).astype(np.float32)[None, ...]


def prepare_image(contents: bytes) -> PreparedImage:
    if not contents or len(contents) > MAX_BYTES:
        raise ValueError("Gunakan foto JPG, PNG, atau WebP berukuran maksimal 10 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(contents)) as source:
                if source.format not in ALLOWED_FORMATS:
                    raise ValueError("Format foto harus JPG, PNG, atau WebP.")
                if source.width * source.height > MAX_PIXELS:
                    raise ValueError("Resolusi foto terlalu besar. Gunakan maksimal 20 megapiksel.")
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Gunakan foto diam, bukan gambar animasi.")
                source.verify()
            with Image.open(io.BytesIO(contents)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                width, height = image.size
                image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                pixels = np.asarray(image).copy()
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ValueError("Foto tidak dapat dibaca. Pilih file gambar lain.") from exc
    return PreparedImage(pixels, width, height, quality_issues(image, width, height))


def sharpness(image: Image.Image) -> float:
    """Variance of the Laplacian on a 512 px copy; low values mean blur."""
    copy = image.convert("L")
    copy.thumbnail((512, 512), Image.Resampling.BILINEAR)
    g = np.asarray(copy, dtype=np.float32)
    if min(g.shape) < 3:
        return 0.0
    edges = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(edges.var())


def quality_issues(image: Image.Image, width: int, height: int) -> list[str]:
    gray = np.asarray(image.convert("L").resize((256, 256)), dtype=np.float32)
    issues: list[str] = []
    if min(width, height) < RULES["min_side"]:
        issues.append(
            f"Foto terlalu kecil. Sisi terpendek minimal {RULES['min_side']} piksel; "
            "gunakan foto asli, bukan tangkapan layar."
        )
    if float(gray.mean()) < RULES["min_brightness"]:
        issues.append("Foto terlalu gelap. Ambil ulang di dekat jendela atau lampu.")
    elif float(gray.mean()) > RULES["max_brightness"]:
        issues.append("Foto terlalu terang. Matikan flash dan hindari cahaya langsung.")
    if float(gray.std()) < RULES["min_contrast"]:
        issues.append("Detail kulit tidak terlihat. Pastikan area keluhan memenuhi bingkai.")
    elif sharpness(image) < RULES["min_sharpness"]:
        issues.append("Foto buram. Tahan ponsel dengan stabil dan ketuk layar untuk fokus.")
    return issues

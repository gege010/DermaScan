"""Download HAM10000 from the ISIC archive and build lesion-grouped arrays.

    python -m training.data            # about 3.2 GB, no account needed

HAM10000 is licensed CC BY-NC 4.0 by the ViDIR Group, Medical University of Vienna
(doi.org/10.1038/sdata.2018.161). By downloading it you accept the ISIC terms of use:
https://challenge.isic-archive.com/terms-of-use/

Training photos are split by lesion, because a quarter of the lesions were photographed more
than once. The official ISIC 2018 test set stays untouched until `training.evaluate`.
"""

from __future__ import annotations

import csv
import io
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from src.dermascan.imaging import INPUT_SIZE, model_input

ROOT = Path(__file__).resolve().parents[1]
RAW, CACHE = ROOT / "data" / "isic2018", ROOT / "data" / "ham10000"
SOURCE = "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_"
FILES = [
    "Training_GroundTruth.zip",
    "Training_LesionGroupings.csv",
    "Training_Supplement.csv",
    "Training_Input.zip",
    "Test_GroundTruth.zip",
    "Test_Supplement.csv",
    "Test_Input.zip",
]
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
VALIDATION_SHARE = 0.15


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = RAW / name
        if target.exists():
            continue
        print(f"Downloading {name}")
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(SOURCE + name, partial)
        partial.rename(target)


def rows(name: str) -> dict[str, dict[str, str]]:
    path = RAW / name
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            member = next(n for n in archive.namelist() if n.endswith(".csv"))
            text = archive.read(member).decode("utf-8-sig")
    else:
        text = path.read_text("utf-8-sig")
    return {row["image"]: row for row in csv.DictReader(io.StringIO(text))}


def grouped_split(labels: list[str], groups: list[str], share: float, seed: int) -> np.ndarray:
    """True for validation. Whole groups move together, and every label keeps its share."""
    chosen: set[str] = set()
    label_of = dict(zip(groups, labels))
    rng = np.random.default_rng(seed)
    for label in sorted(set(labels)):
        members = sorted(g for g, own in label_of.items() if own == label)
        chosen.update(rng.permutation(members)[: max(1, round(len(members) * share))])
    return np.array([g in chosen for g in groups])


def _read(job: tuple[str, list[str]]) -> np.ndarray:
    archive_name, names = job
    out = np.empty((len(names), *INPUT_SIZE, 3), np.uint8)
    with zipfile.ZipFile(RAW / archive_name) as archive:
        folder = archive_name.removesuffix(".zip")
        for i, name in enumerate(names):
            with Image.open(archive.open(f"ISIC2018_Task3_{folder}/{name}.jpg")) as image:
                out[i] = model_input(image)
    return out


def load_images(archive_name: str, names: list[str]) -> np.ndarray:
    jobs = [(archive_name, names[i : i + 200]) for i in range(0, len(names), 200)]
    with ProcessPoolExecutor() as pool:
        return np.concatenate(list(pool.map(_read, jobs)))


def build() -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for part, prefix in (("train", "Training"), ("test", "Test")):
        truth = rows(f"{prefix}_GroundTruth.zip")
        extra = rows(f"{prefix}_Supplement.csv")
        names = sorted(truth)
        labels = [next(c for c in CLASSES if float(truth[n][c.upper()]) == 1) for n in names]
        result[f"{part}_y"] = np.array([CLASSES.index(x) for x in labels])
        result[f"{part}_name"] = np.array(names)
        for key in ("dataset", "localization"):
            result[f"{part}_{key}"] = np.array([extra[n][key] for n in names])
        if part == "train":
            lesions = rows("Training_LesionGroupings.csv")
            groups = [lesions[n]["lesion_id"] for n in names]
            result["train_lesion"] = np.array(groups)
            result["train_is_val"] = grouped_split(labels, groups, VALIDATION_SHARE, seed=42)
        result[f"{part}_x"] = load_images(f"{prefix}_Input.zip", names)
    return result


def load() -> dict[str, np.ndarray]:
    """Labels in memory, photos read from disk as they are needed."""
    with np.load(CACHE / "labels.npz") as labels:
        images = {x: np.load(CACHE / f"{x}.npy", mmap_mode="r") for x in ("train_x", "test_x")}
        return {**labels, **images}


def main() -> None:
    download()
    arrays = build()
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in ("train_x", "test_x"):
        np.save(CACHE / f"{name}.npy", arrays.pop(name))
    np.savez(CACHE / "labels.npz", **arrays)
    held = arrays["train_is_val"]
    print(f"{(~held).sum()} train, {held.sum()} validation, {len(arrays['test_y'])} test photos")


if __name__ == "__main__":
    main()

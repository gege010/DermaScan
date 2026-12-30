"""Measure how many test photos of the original model also have a twin in training.

The clinical source already contained augmented copies on disk (crop, flip, hue,
superpixel, ...) before train.py split it at random, and HAM10000 holds several
photos per lesion. Both inflate the saved metrics. Needs pandas and scikit-learn:

    python research/original-model/audit_split.py            # print the numbers
    python research/original-model/audit_split.py --write    # refresh content/model-report.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path, PureWindowsPath

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
AUGMENTATION = re.compile(
    r"^(flip--?\d|Crop-\d+_(0300|100300|100400|\d{4})|Resize-\d+_\d{3}"
    r"|hue-(50|100|150|200)|saturation-(50|100|150|200)"
    r"|padd-\d+_(100100|1000|0100|00)|superpixels-(100|200|25|50|75))"
)


def original_name(path: str, lesions: dict[str, str]) -> str:
    name = PureWindowsPath(path).name
    if name.startswith("ISIC"):
        stem = name.rsplit(".", 1)[0]
        return lesions.get(stem, stem)
    stem = re.split(r"__Protect|_jpg\.rf", name)[0]
    return AUGMENTATION.sub("", re.sub(r"-Copy$", "", stem)).lower()


def audit() -> dict[str, dict]:
    frame = pd.read_csv(ROOT / "data/processed/combined_clean.csv")
    meta = pd.read_csv(ROOT / "data/raw/HAM10000_metadata.csv")
    lesions = dict(zip(meta.image_id, meta.lesion_id))
    frame["origin"] = [original_name(p, lesions) for p in frame.image_path]
    # Same calls and seed as train.py.
    train, rest = train_test_split(frame, test_size=0.2, stratify=frame.dx, random_state=42)
    _, test = train_test_split(rest, test_size=0.5, stratify=rest.dx, random_state=42)
    seen = set(zip(train.dx, train.origin))
    return {
        label: {
            "files": int((frame.dx == label).sum()),
            "originals": int(frame[frame.dx == label].origin.nunique()),
            "test_images": len(rows),
            "leaked": sum((label, origin) in seen for origin in rows.origin),
        }
        for label, rows in test.groupby("dx")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    result = audit()
    path = ROOT / "content/model-report.json"
    everything = json.loads(path.read_text("utf-8"))
    report = everything["original"]
    for item in report["classes"]:
        item.update(result[item["code"]])
    for domain in ("clinical", "dermoscopy"):
        rows = [x for x in report["classes"] if x["domain"] == domain]
        tested, leaked = (sum(x[k] for x in rows) for k in ("test_images", "leaked"))
        report[f"{domain}_leak"] = round(leaked / tested, 4)
        print(f"{domain}: {leaked} of {tested} test photos have a twin in training")
    if write:
        path.write_text(json.dumps(everything, indent=2, ensure_ascii=False) + "\n", "utf-8")


if __name__ == "__main__":
    main()

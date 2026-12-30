"""How much does a random photo split flatter a model, compared with a split by lesion?

    python -m training.leakage

The original DermaScan model was scored on a random split. This repeats that mistake on
purpose: the same features and classifier, scored on a random split, on a split by lesion,
and on the official test set of new lesions. Only the way of splitting differs.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from training.data import CLASSES, ROOT, grouped_split, load
from training.metrics import recalls

OUTPUT = ROOT / "training" / "results" / "leakage.json"
EMBEDDINGS = ROOT / "data" / "embeddings.npz"
REPEATS, SHARE = 5, 0.2


def embeddings(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if not EMBEDDINGS.exists():
        backbone = keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", pooling="avg", input_shape=(224, 224, 3)
        )
        vectors = {
            part: np.concatenate(
                [
                    backbone.predict(data[f"{part}_x"][i : i + 512].astype("float32"), verbose=0)
                    for i in range(0, len(data[f"{part}_x"]), 512)
                ]
            )
            for part in ("train", "test")
        }
        np.savez(EMBEDDINGS, **vectors)
    with np.load(EMBEDDINGS) as saved:
        return saved["train"], saved["test"]


MODELS = {
    "nearest_photo": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1)),
    "logistic_regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=0.01, max_iter=300, class_weight="balanced")
    ),
}


def scores(model, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    found = recalls(model.predict(x), y)
    return {"balanced_accuracy": found.mean(), "melanoma_recall": found[CLASSES.index("mel")]}


def main() -> None:
    data = load()
    y, lesions, test_y = data["train_y"], data["train_lesion"], data["test_y"]
    x, test_x = embeddings(data)
    names = [CLASSES[i] for i in y]
    result = {"repeats": REPEATS, "test_share": SHARE, "models": {}}
    for kind, make in MODELS.items():
        runs: dict[str, list[dict[str, float]]] = {"random": [], "by_lesion": [], "new_lesions": []}
        for seed in range(REPEATS):
            for split, groups in (("random", data["train_name"]), ("by_lesion", lesions)):
                held = grouped_split(names, groups.tolist(), SHARE, seed)
                model = make().fit(x[~held], y[~held])
                runs[split].append(scores(model, x[held], y[held]))
                if split == "by_lesion":
                    runs["new_lesions"].append(scores(model, test_x, test_y))
        result["models"][kind] = {
            split: {
                key: {
                    "mean": round(float(np.mean([r[key] for r in found])), 4),
                    "sd": round(float(np.std([r[key] for r in found], ddof=1)), 4),
                }
                for key in found[0]
            }
            for split, found in runs.items()
        }
    held = grouped_split(names, data["train_name"].tolist(), SHARE, 0)
    twins = np.isin(lesions[held], lesions[~held])
    result["random_split_twins"] = round(float(twins.mean()), 4)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

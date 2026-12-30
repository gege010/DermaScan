"""Find official test photos that show a lesion from the training photos.

    python -m training.twins

The organisers publish no lesion identifiers for the test set. This compares every test photo
with the training photos that look most like it, by matching small skin details (SIFT) and
asking whether one shift, turn and zoom explains the matches. The same check on training
photos, whose lesions are known, shows how often it is right.
"""

from __future__ import annotations

import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import cache, lru_cache

import cv2
import numpy as np

from training.data import RAW, ROOT, load
from training.leakage import embeddings

OUTPUT = ROOT / "training" / "results" / "test_twins.json"
NEIGHBOURS, MIN_MATCHES, WIDTH = 10, 12, 450
Photo = tuple[str, str]  # archive part, photo name


@cache
def archive(part: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(RAW / f"{part}_Input.zip")


@lru_cache(2000)
def details(photo: Photo) -> tuple[np.ndarray, np.ndarray | None]:
    part, name = photo
    raw = archive(part).read(f"ISIC2018_Task3_{part}_Input/{name}.jpg")
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    gray = cv2.resize(gray, (WIDTH, gray.shape[0] * WIDTH // gray.shape[1]))
    gray = cv2.createCLAHE(3.0, (8, 8)).apply(gray)
    points, vectors = cv2.SIFT_create(600, contrastThreshold=0.02).detectAndCompute(gray, None)
    return np.float32([p.pt for p in points]), vectors


def agreement(a, b) -> int:
    """How many details agree on a single plausible move from one photo to the other."""
    (points_a, a), (points_b, b) = a, b
    if a is None or b is None or min(len(a), len(b)) < 4:
        return 0
    pairs = [
        first
        for first, second in cv2.BFMatcher().knnMatch(a, b, k=2)
        if first.distance < 0.75 * second.distance
    ]
    if len(pairs) < 4:
        return 0
    source = points_a[[m.queryIdx for m in pairs]]
    target = points_b[[m.trainIdx for m in pairs]]
    move, kept = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=4)
    if move is None or not 0.4 < np.hypot(move[0, 0], move[1, 0]) < 2.5:
        return 0
    # Count places, not repeats: one hair can give many details at the same spot.
    cells = {tuple(p) for p in (source[kept.ravel() == 1] // 8).astype(int)}
    return len(cells)


def compare(job: tuple[Photo, list[Photo]]) -> list[int]:
    cv2.setNumThreads(1)
    photo, others = job
    own = details(photo)
    return [agreement(own, details(other)) for other in others]


def run(jobs: list[tuple[Photo, list[Photo]]]) -> list[list[int]]:
    with ProcessPoolExecutor() as pool:
        return list(pool.map(compare, jobs, chunksize=8))


def main() -> None:
    data = load()
    train, test = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in embeddings(data))
    names, lesions = data["train_name"], data["train_lesion"]
    rng = np.random.default_rng(0)

    # How often is the check right? Training lesions are known.
    likeness = train @ train.T
    same_lesion = lesions[:, None] == lesions[None]
    np.fill_diagonal(likeness, -1)
    repeated = np.flatnonzero(same_lesion.sum(1) > 1)
    known = rng.choice(repeated, 300, replace=False)
    pairs = [(i, next(j for j in np.flatnonzero(same_lesion[i]) if j != i)) for i in known]
    others = rng.choice(len(names), 300, replace=False)
    closest = [np.argsort(-np.where(same_lesion[i], -1, likeness[i]))[:NEIGHBOURS] for i in others]
    hit = run([(("Training", names[i]), [("Training", names[j])]) for i, j in pairs])
    miss = run(
        [
            (("Training", names[i]), [("Training", names[j]) for j in near])
            for i, near in zip(others, closest)
        ]
    )

    near = np.argsort(-(test @ train.T), axis=1)[:, :NEIGHBOURS]
    jobs = [
        (("Test", name), [("Training", names[j]) for j in row])
        for name, row in zip(data["test_name"], near)
    ]
    found = []
    for (photo, _), row, counts in zip(jobs, near, run(jobs)):
        best = int(np.argmax(counts))
        if counts[best] >= MIN_MATCHES:
            found.append(
                {"test": str(photo[1]), "train": str(names[row[best]]), "matches": counts[best]}
            )
    result = {
        "minimum_matches": MIN_MATCHES,
        "known_pairs_found": round(float(np.mean([c[0] >= MIN_MATCHES for c in hit])), 4),
        "other_lesions_matched": round(float(np.mean([max(c) >= MIN_MATCHES for c in miss])), 4),
        "twins": sorted(found, key=lambda t: -t["matches"]),
    }
    OUTPUT.write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    print({k: v for k, v in result.items() if k != "twins"}, len(found), "test photos")


if __name__ == "__main__":
    main()

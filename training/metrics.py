"""Small, tested metric helpers. Only NumPy, so they run in CI without TensorFlow."""

from __future__ import annotations

import numpy as np

from training.data import CLASSES

MALIGNANT = [CLASSES.index(c) for c in ("mel", "bcc", "akiec")]


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """The single divisor that makes validation scores least surprising (Guo et al., 2017)."""
    grid = np.geomspace(0.25, 4, 400)
    rows = np.arange(len(labels))
    losses = [-np.log(softmax(logits / t)[rows, labels] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(losses))])


def threshold_for_sensitivity(score: np.ndarray, positive: np.ndarray, target: float) -> float:
    """The highest cut-off that still catches the target share of positives."""
    ranked = np.sort(score[positive])[::-1]
    return float(ranked[int(np.ceil(target * len(ranked))) - 1])


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Chance that a random positive scores above a random negative; ties count half."""
    order = np.sort(score)
    ranks = (np.searchsorted(order, score, "left") + np.searchsorted(order, score, "right") + 1) / 2
    n = positive.sum()
    return float((ranks[positive].sum() - n * (n + 1) / 2) / (n * (~positive).sum()))


def calibration_error(probabilities: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    top = probabilities.max(axis=1)
    right = probabilities.argmax(axis=1) == labels
    index = np.minimum((top * bins).astype(int), bins - 1)
    return float(
        sum(
            abs(right[index == b].mean() - top[index == b].mean()) * (index == b).mean()
            for b in np.unique(index)
        )
    )


def recalls(predicted: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.array([(predicted[labels == c] == c).mean() for c in range(len(CLASSES))])


def macro_f1(predicted: np.ndarray, labels: np.ndarray) -> float:
    hits = np.array([((predicted == c) & (labels == c)).sum() for c in range(len(CLASSES))])
    total = np.bincount(predicted, minlength=len(CLASSES)) + np.bincount(
        labels, minlength=len(CLASSES)
    )
    return float((2 * hits / np.maximum(total, 1)).mean())


def interval(statistic, labels: np.ndarray, rounds: int = 1000, seed: int = 0) -> list[float]:
    """95% bootstrap interval. Resamples within each label, so no label can vanish."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    draws = [
        statistic(np.concatenate([rng.choice(g, len(g)) for g in groups])) for _ in range(rounds)
    ]
    return [round(float(v), 4) for v in np.percentile(draws, [2.5, 97.5])]

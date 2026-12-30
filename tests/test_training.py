import numpy as np
import pytest

from training.data import CLASSES, grouped_split
from training.metrics import (
    auc,
    calibration_error,
    fit_temperature,
    interval,
    macro_f1,
    recalls,
    softmax,
    threshold_for_sensitivity,
)


def test_a_lesion_never_sits_on_both_sides_of_the_split():
    rng = np.random.default_rng(1)
    lesions = [f"lesion-{i}" for i in range(300)]
    label_of = {name: ("mel" if i % 10 == 0 else "nv") for i, name in enumerate(lesions)}
    groups = rng.choice(lesions, 900).tolist()
    labels = [label_of[g] for g in groups]
    held = grouped_split(labels, groups, 0.2, seed=42)
    groups, labels = np.array(groups), np.array(labels)
    assert not set(groups[held]) & set(groups[~held])
    assert set(labels[held]) == {"mel", "nv"}
    assert held.mean() == pytest.approx(0.2, abs=0.05)
    assert (held == grouped_split(labels.tolist(), groups.tolist(), 0.2, seed=42)).all()


def test_auc_counts_ties_as_half():
    positive = np.array([False, False, True, True])
    assert auc(np.array([0.1, 0.4, 0.35, 0.8]), positive) == 0.75
    assert auc(np.full(4, 0.5), positive) == 0.5


def test_threshold_catches_the_target_share():
    score = np.linspace(0, 1, 101)
    positive = score > 0.5
    threshold = threshold_for_sensitivity(score, positive, 0.9)
    assert (score[positive] >= threshold).mean() >= 0.9
    assert (score[positive] >= threshold + 0.01).mean() < 0.9


def test_temperature_undoes_overconfidence():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(4000, len(CLASSES)))
    labels = np.array([rng.choice(len(CLASSES), p=p) for p in softmax(logits)])
    assert fit_temperature(logits * 3, labels) == pytest.approx(3, rel=0.12)
    assert calibration_error(softmax(logits), labels) < calibration_error(
        softmax(logits * 3), labels
    )


def test_recall_f1_and_interval():
    labels = np.repeat(np.arange(len(CLASSES)), 10)
    predicted = labels.copy()
    predicted[:5] = 1
    assert recalls(predicted, labels)[0] == 0.5
    assert macro_f1(labels, labels) == 1
    low, high = interval(lambda i: (predicted[i] == labels[i]).mean(), labels, rounds=200)
    assert low < (predicted == labels).mean() < high <= 1

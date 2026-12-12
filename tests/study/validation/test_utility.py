import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsClassifier

from study.validation.utility import (
    BASELINE,
    RANDOM,
    accuracy_changes,
    prune_and_score,
    pruned_indices,
    summarise,
)


def test_pruning_removes_the_hardest_series_and_never_a_whole_class():
    y = np.array([0] * 10 + [1] * 2)
    hardness = np.arange(12.0)  # the two series of class 1 are the hardest
    keep = pruned_indices(hardness, y, 0.5)
    assert set(y[keep]) == {0, 1} and (y[keep] == 1).sum() == 2
    assert len(keep) == 6 and 9 not in keep and 8 not in keep


def test_fraction_zero_keeps_everything():
    y = np.repeat([0, 1], 10)
    np.testing.assert_array_equal(pruned_indices(np.random.rand(20), y, 0.0), np.arange(20))


def _noisy_task(rng):
    y = np.repeat([0, 1], 60)
    X = rng.normal(size=(120, 4)) + y[:, None] * 2.0
    flipped = rng.choice(120, 18, replace=False)
    noisy = y.copy()
    noisy[flipped] = 1 - noisy[flipped]
    test_y = np.repeat([0, 1], 100)
    return (X, noisy), (rng.normal(size=(200, 4)) + test_y[:, None] * 2.0, test_y), flipped


def test_pruning_mislabelled_series_beats_pruning_at_random():
    rng = np.random.default_rng(0)
    train, test, flipped = _noisy_task(rng)
    oracle = np.zeros(120)
    oracle[flipped] = 1.0
    hardness = {"oracle": oracle, RANDOM: rng.uniform(size=120)}
    classifiers = {"knn": lambda seed: KNeighborsClassifier(1)}
    result = prune_and_score(train, test, hardness, classifiers, 0, (0.15,))
    accuracy = result.set_index(["selector", "fraction"])["accuracy"]
    assert accuracy["oracle", 0.15] > accuracy[BASELINE, 0.0]
    assert accuracy["oracle", 0.15] > accuracy[RANDOM, 0.15]


def test_summary_compares_each_selector_with_random_pruning_per_classifier_and_fraction():
    rows = []
    for i, dataset in enumerate("abcdef"):
        rows += [
            (dataset, 0, "knn", BASELINE, 0.0, 0.80),
            (dataset, 0, "knn", "oracle", 0.1, 0.85),
            (dataset, 0, "knn", RANDOM, 0.1, 0.79 + 0.001 * i),
        ]
    runs = pd.DataFrame(
        rows, columns=["dataset", "seed", "classifier", "selector", "fraction", "accuracy"]
    ).assign(noise=0.0)
    summary = summarise(accuracy_changes(runs)).set_index("selector")
    assert summary.loc["oracle", "mean_change"] == pytest.approx(0.05)
    assert summary.loc["oracle", "vs_random"] > 0

import numpy as np
import pandas as pd
import pytest

from tsihm.measures.base import BaseTSMeasure
from tsihm.pool import OutOfFoldProbabilities
from tsihm.validation.label_noise import (
    detection_scores,
    flip_labels,
    pool_baselines,
    run,
    run_dataset,
)


def test_flipped_labels_change_class_at_the_requested_rate_and_keep_every_class():
    y = np.repeat([0, 1, 2], 40)
    noisy, flipped = flip_labels(y, 0.1, np.random.default_rng(0))
    assert flipped.sum() == 12 and (noisy != y).sum() == 12
    assert ((noisy != y) == flipped).all()
    assert set(noisy) == {0, 1, 2}
    rare = np.array([0] * 30 + [1])
    _, kept = flip_labels(rare, 0.5, np.random.default_rng(0))
    assert not kept[30]  # the only series of its class is never flipped


def test_a_measure_that_marks_the_flipped_series_gets_perfect_scores():
    flipped = np.zeros(50, dtype=bool)
    flipped[:5] = True
    scores = pd.DataFrame({"oracle": flipped.astype(float), "flat": np.zeros(50)})
    result = detection_scores(scores, flipped, np.arange(50.0))
    assert result["auc"]["oracle"] == 1.0 and result["precision"]["oracle"] == 1.0
    assert result["auc"]["flat"] == 0.5
    assert result["precision"]["flat"] == pytest.approx(0.1)  # chance: 5 of 50


def test_the_pool_baseline_reads_the_stored_probabilities_against_the_noisy_labels():
    values = np.zeros((2, 4, 2))
    values[:, :, 0] = 0.9
    values[:, :, 1] = 0.1
    predictions = OutOfFoldProbabilities(values, ["a", "b"], np.array([0, 1]), 5)
    baseline = pool_baselines(predictions, np.array([0, 0, 1, 1]))
    assert list(baseline.columns) == ["pool_probability", "pool_error"]
    np.testing.assert_allclose(baseline["pool_probability"], [0.1, 0.1, 0.9, 0.9])


class DistanceToClassMean(BaseTSMeasure):
    """Cheap and seed-free: how far a series is from the mean of its (noisy) class."""

    name = "far_from_class"
    axis = "raw"

    def score(self, X, y, cache=None):
        means = {c: X[y == c].mean(axis=0) for c in np.unique(y)}
        return np.array([np.linalg.norm(x - means[c]) for x, c in zip(X, y, strict=True)])


@pytest.fixture
def run_folder(tmp_path):
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 40)
    X = rng.normal(size=(80, 20)) + y[:, None] * 3.0
    folder = tmp_path / "seed=0" / "toy"
    folder.mkdir(parents=True)
    values = np.zeros((2, 80, 2))
    values[:, np.arange(80), y] = 0.8
    values[:, np.arange(80), 1 - y] = 0.2
    np.savez(
        folder / "oof_probabilities.npz",
        values=values,
        model_names=np.array(["a", "b"]),
        classes=np.array([0, 1]),
        n_folds=5,
    )
    return tmp_path, X, y


def test_the_noisy_measures_are_computed_once_and_a_mislabelled_series_stands_out(run_folder):
    root, X, y = run_folder
    results = run_dataset("toy", X, y, root, 0, (0.1,), lambda seed: [DistanceToClassMean()])
    assert results["auc", 0.1]["far_from_class"] > 0.95
    assert (root / "label_noise" / "seed=0" / "toy" / "rate=0.1.csv").exists()
    again = run_dataset(
        "toy", X, y, root, 0, (0.1,), lambda seed: []
    )  # read back, nothing computed
    assert again["auc", 0.1]["far_from_class"] == results["auc", 0.1]["far_from_class"]


def test_the_study_averages_the_seeds_into_a_table_per_metric_and_rate(run_folder):
    root, X, y = run_folder
    tables = run(
        root, ["toy"], (0,), (0.1, 0.2), lambda name: (X, y), lambda seed: [DistanceToClassMean()]
    )
    assert set(tables) == {(m, r) for m in ("auc", "precision", "auc_hard") for r in (0.1, 0.2)}
    assert {"far_from_class", "pool_probability", "pool_error"} <= set(tables["auc", 0.1].columns)

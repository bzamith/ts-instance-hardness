import numpy as np
import pandas as pd
import pytest

from tsihm import experiment
from tsihm.data import TimeSeriesDataset
from tsihm.measures.temporal import (
    BadHubness,
    DistanceDisagreement,
)


def test_runner_computes_only_the_columns_that_are_missing(tmp_path, monkeypatch, noisy_labels):
    X, y, _ = noisy_labels
    dataset = TimeSeriesDataset("toy", X, y, np.array([0, 1]))
    calls = []

    class Recorder(DistanceDisagreement):
        def score(self, X, y, cache=None):
            calls.append("DDS")
            return super().score(X, y, cache)

    class Hub(BadHubness):
        def score(self, X, y, cache=None):
            calls.append("IH_hub")
            return super().score(X, y, cache)

    monkeypatch.setattr(experiment, "default_measures", lambda seed: [Recorder(), Hub()])
    experiment.run_dataset(dataset, 0, tmp_path, fast=True)
    assert calls == ["DDS", "IH_hub"]

    path = tmp_path / "seed=0" / "toy" / "measures.csv"
    stored = pd.read_csv(path)
    stored["DDS"] = -1.0  # a sentinel: a recomputed column would overwrite it
    stored.drop(columns="IH_hub").to_csv(path, index=False)

    calls.clear()
    experiment.run_dataset(dataset, 0, tmp_path, fast=True)
    assert calls == ["IH_hub"]
    result = pd.read_csv(path)
    assert (result["DDS"] == -1.0).all() and list(result.columns) == ["DDS", "IH_hub"]
    assert set(pd.read_csv(path.parent / "timings.csv", index_col=0).index) == {"DDS", "IH_hub"}


def test_runner_recomputes_a_measure_whose_version_changed(tmp_path, monkeypatch, noisy_labels):
    X, y, _ = noisy_labels
    dataset = TimeSeriesDataset("toy", X, y, np.array([0, 1]))
    calls = []

    class Versioned(DistanceDisagreement):
        version = 1

        def score(self, X, y, cache=None):
            calls.append(self.version)
            return super().score(X, y, cache) + self.version

    monkeypatch.setattr(experiment, "default_measures", lambda seed: [Versioned()])
    experiment.run_dataset(dataset, 0, tmp_path, fast=True)
    experiment.run_dataset(dataset, 0, tmp_path, fast=True)
    assert calls == [1]  # unchanged: read back from disk

    Versioned.version = 2
    experiment.run_dataset(dataset, 0, tmp_path, fast=True)
    assert calls == [1, 2]
    stored = pd.read_csv(tmp_path / "seed=0" / "toy" / "measures.csv")
    assert list(stored.columns) == ["DDS"]  # replaced, not duplicated


def test_an_interrupted_measure_keeps_everything_already_computed(
    tmp_path, monkeypatch, noisy_labels
):
    """The first measure is saved before the second one fails; the rerun computes only the second."""

    X, y, _ = noisy_labels
    dataset = TimeSeriesDataset("toy", X, y, np.array([0, 1]))
    calls = []
    fail = {"on": True}

    class First(DistanceDisagreement):
        def score(self, X, y, cache=None):
            calls.append("first")
            return super().score(X, y, cache)

    class Second(BadHubness):
        def score(self, X, y, cache=None):
            calls.append("second")
            if fail["on"]:
                raise RuntimeError("interrupted")
            return super().score(X, y, cache)

    monkeypatch.setattr(experiment, "default_measures", lambda seed: [First(), Second()])
    with pytest.raises(Exception, match="interrupted"):
        experiment.run_dataset(dataset, 0, tmp_path, fast=True)

    folder = tmp_path / "seed=0" / "toy"
    assert list(pd.read_csv(folder / "measures.csv").columns) == ["DDS"]  # kept
    assert set(pd.read_csv(folder / "timings.csv", index_col=0).index) == {"DDS"}

    fail["on"] = False
    calls.clear()
    experiment.run_dataset(dataset, 0, tmp_path, fast=True)
    assert calls == ["second"]
    assert list(pd.read_csv(folder / "measures.csv").columns) == ["DDS", "IH_hub"]

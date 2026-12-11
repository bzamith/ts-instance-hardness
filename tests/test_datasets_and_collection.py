import numpy as np
import pandas as pd
import pytest
from aeon.datasets.tsc_datasets import univariate2015, univariate_equal_length

from tsihm import experiment
from tsihm.data import DATASETS, TimeSeriesDataset, completed
from tsihm.measures.temporal import DistanceDisagreement


def test_the_datasets_are_a_fixed_list_of_the_archive():
    assert len(DATASETS) == len(set(DATASETS)) == 86
    assert set(univariate2015) <= set(DATASETS) <= set(univariate_equal_length)
    assert "Chinatown" in DATASETS and list(DATASETS) == sorted(DATASETS, key=str.lower)


@pytest.fixture
def toy(noisy_labels):
    X, y, _ = noisy_labels
    return TimeSeriesDataset("toy", X, y, np.array([0, 1]))


def test_run_skips_what_the_protocol_cannot_support_and_records_why(tmp_path, toy, monkeypatch):
    tiny = TimeSeriesDataset("tiny", toy.X[:6], np.array([0, 0, 0, 0, 0, 1]), np.array([0, 1]))
    monkeypatch.setattr(experiment, "default_measures", lambda seed: [DistanceDisagreement()])
    monkeypatch.setattr(experiment, "load_ucr", lambda name: {"toy": toy, "tiny": tiny}[name])
    experiment.run(["toy", "tiny"], [0], tmp_path, fast=True)
    assert pd.read_csv(tmp_path / "skipped.csv", index_col=0).index.tolist() == ["tiny"]
    assert not (tmp_path / "seed=0" / "tiny").exists()
    assert list(pd.read_csv(tmp_path / "correlation_probability.csv", index_col=0).index) == ["toy"]


def test_max_instances_skips_the_large_datasets(tmp_path, toy, monkeypatch):
    monkeypatch.setattr(experiment, "default_measures", lambda seed: [DistanceDisagreement()])
    monkeypatch.setattr(experiment, "load_ucr", lambda name: toy)
    experiment.run(["toy"], [0], tmp_path, fast=True, max_instances=10)
    assert "more than 10" in pd.read_csv(tmp_path / "skipped.csv", index_col=0).loc["toy", "reason"]


def test_a_partial_rerun_does_not_shrink_the_summary(tmp_path, toy, monkeypatch):
    monkeypatch.setattr(experiment, "default_measures", lambda seed: [DistanceDisagreement()])
    other = TimeSeriesDataset("other", toy.X[::-1].copy(), toy.y[::-1].copy(), toy.classes)
    monkeypatch.setattr(experiment, "load_ucr", lambda name: {"toy": toy, "other": other}[name])
    experiment.run(["toy", "other"], [0], tmp_path, fast=True)
    experiment.run(["toy"], [0], tmp_path, fast=True)
    table = pd.read_csv(tmp_path / "correlation_probability.csv", index_col=0)
    assert sorted(table.index) == ["other", "toy"]


def test_completed_lists_the_datasets_with_a_finished_run_for_every_seed(
    tmp_path, toy, monkeypatch
):
    monkeypatch.setattr(experiment, "default_measures", lambda seed: [DistanceDisagreement()])
    experiment.run_dataset(toy, 0, tmp_path, fast=True)
    assert completed(tmp_path, ["toy", "absent"], [0]) == ["toy"]
    assert completed(tmp_path, ["toy"], [0, 1]) == []
    assert completed(tmp_path, None, [0]) == ["toy"]


def test_a_dataset_that_fails_is_recorded_and_the_others_still_run(tmp_path, toy, monkeypatch):
    monkeypatch.setattr(experiment, "default_measures", lambda seed: [DistanceDisagreement()])
    monkeypatch.setattr(experiment, "load_ucr", lambda name: toy)
    original = experiment.run_dataset

    def flaky(dataset, seed, out_dir, *args, **kwargs):
        if seed == 13:
            raise MemoryError("matrix too large")
        return original(dataset, seed, out_dir, *args, **kwargs)

    monkeypatch.setattr(experiment, "run_dataset", flaky)
    experiment.run(["toy"], [0, 13], tmp_path, fast=True)
    reason = pd.read_csv(tmp_path / "skipped.csv", index_col=0).loc["toy", "reason"]
    assert reason.startswith("MemoryError")
    assert completed(tmp_path, None, [0]) == []  # a listed dataset is left out of the analyses

    monkeypatch.setattr(experiment, "run_dataset", original)
    experiment.run(["toy"], [0, 13], tmp_path, fast=True)  # it runs now: no longer listed
    assert pd.read_csv(tmp_path / "skipped.csv", index_col=0).empty
    assert completed(tmp_path, None, [0, 13]) == ["toy"]

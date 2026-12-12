import numpy as np
import pandas as pd
import pytest
from aeon.datasets.tsc_datasets import univariate2015, univariate_equal_length

from study import experiment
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


def test_datasets_run_from_the_cheapest_to_the_most_expensive(tmp_path, toy, monkeypatch):
    from tsihm.data import smallest_first

    inventory = tmp_path / "datasets.csv"
    pd.DataFrame(
        {"n": [500, 100, 100, 300], "length": [10, 400, 50, 10]},
        index=pd.Index(["big", "long", "short", "mid"], name="dataset"),
    ).to_csv(inventory)
    # n^2 * length: short 0.5M, mid 0.9M, long 4M, big 2.5M
    assert smallest_first(["big", "long", "short", "mid", "unknown"], inventory) == [
        "short",
        "mid",
        "big",
        "long",
        "unknown",
    ]
    assert smallest_first(["b", "a"], tmp_path / "missing.csv") == ["b", "a"]

    seen = []
    monkeypatch.setattr(experiment, "default_measures", lambda seed: [DistanceDisagreement()])
    monkeypatch.setattr(experiment, "load_ucr", lambda name: seen.append(name) or toy)
    pd.DataFrame(
        {"n": [50, 5], "length": [10, 10]}, index=pd.Index(["a", "b"], name="dataset")
    ).to_csv(inventory)
    experiment.run(["a", "b"], [0], tmp_path, fast=True)
    assert seen == ["b", "a"]


def test_collect_only_rebuilds_the_correlation_tables_from_disk(tmp_path, toy, monkeypatch):
    monkeypatch.setattr(experiment, "default_measures", lambda seed: [DistanceDisagreement()])
    monkeypatch.setattr(experiment, "load_ucr", lambda name: toy)
    experiment.run(["toy"], [0], tmp_path, fast=True)
    table = tmp_path / "correlation_probability.csv"
    expected = table.read_text()
    table.unlink()

    def forbidden(*args, **kwargs):
        raise AssertionError("collect-only must not run the protocol")

    monkeypatch.setattr(experiment, "run", forbidden)
    experiment.main(["--collect-only", "--seeds", "0", "--out", str(tmp_path)])
    assert table.read_text() == expected


def test_a_dataset_above_the_cost_cap_is_skipped_with_the_reason(tmp_path, toy, monkeypatch):
    monkeypatch.setattr(experiment, "default_measures", lambda seed: [DistanceDisagreement()])
    monkeypatch.setattr(experiment, "load_ucr", lambda name: toy)
    cost = toy.n_instances**2 * toy.X.shape[1]
    experiment.run(["toy"], [0], tmp_path / "under", fast=True, max_cost=cost)
    assert (tmp_path / "under" / "seed=0" / "toy").exists()
    experiment.run(["toy"], [0], tmp_path / "over", fast=True, max_cost=cost - 1)
    reason = pd.read_csv(tmp_path / "over" / "skipped.csv", index_col=0).loc["toy", "reason"]
    assert "n^2 * length" in reason and not (tmp_path / "over" / "seed=0" / "toy").exists()

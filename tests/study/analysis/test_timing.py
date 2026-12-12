import numpy as np
import pandas as pd
import pytest

from study import experiment
from study.analysis.timing import estimate_pool_seconds, summary, time_measures
from tsihm.data import TimeSeriesDataset
from tsihm.measures.temporal import DistanceDisagreement
from tsihm.pool import cross_val_pool_probabilities
from tsihm.pool.classifiers import fast_pool


@pytest.fixture(scope="module")
def dataset(noisy_labels):
    X, y, _ = noisy_labels
    return TimeSeriesDataset("toy", X, y, np.array([0, 1]))


def test_the_pool_records_the_seconds_of_each_member(dataset):
    predictions = cross_val_pool_probabilities(dataset.X, dataset.y, fast_pool(0), cv=3)
    assert set(predictions.seconds) == set(predictions.model_names)
    assert all(value > 0 for value in predictions.seconds.values())


def test_seconds_survive_a_round_trip_through_the_artifact(tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(experiment, "default_measures", lambda seed: [DistanceDisagreement()])
    experiment.run_dataset(dataset, 0, tmp_path, fast=True)
    folder = tmp_path / "seed=0" / "toy"
    recorded = pd.read_csv(folder / "pool_timings.csv", index_col=0)["seconds"]
    assert set(recorded.index) == {"knn_dtw", "rocket", "catch22"} and (recorded > 0).all()

    experiment.run_dataset(dataset, 0, tmp_path, fast=True)  # read back from the cache
    assert pd.read_csv(folder / "pool_timings.csv", index_col=0)["seconds"].equals(recorded)


def test_each_measure_is_timed_alone_so_a_dtw_measure_pays_for_its_matrix(dataset):
    alone = time_measures(dataset, repeats=1, names=["kDN_dtw", "LSC_dtw", "kDN_euclidean"])
    assert list(alone.index) == ["kDN_dtw", "LSC_dtw", "kDN_euclidean"] and (alone > 0).all()
    # LSC_dtw would be nearly free in a shared run; alone it recomputes the DTW matrix
    assert alone["LSC_dtw"] > 0.3 * alone["kDN_dtw"]


def test_pool_estimate_is_one_fold_scaled_by_the_fold_count(dataset):
    estimate = estimate_pool_seconds(dataset, fast=True, cv=5)
    assert set(estimate.index) == {"knn_dtw", "rocket", "catch22"} and (estimate > 0).all()


def test_summary_expresses_each_measure_as_a_share_of_the_pool():
    table = summary(pd.Series({"a": 2.0, "b": 1.0}), pool_seconds=10.0)
    assert table.index.tolist() == ["b", "a"] and table["share_of_pool"].tolist() == [0.1, 0.2]

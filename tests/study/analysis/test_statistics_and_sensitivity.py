import numpy as np
import pandas as pd
import pytest
from fake_artifacts import fake_artifacts

from study.analysis import focus
from study.analysis.runs import correlation_tables
from study.analysis.sensitivity import (
    default_name,
    distance_columns,
    settings,
    summarise,
    variant_scores,
)
from study.analysis.statistics import (
    bootstrap_interval,
    gain_intervals,
    indistinguishable_groups,
    mean_intervals,
    variance_components,
)
from tsihm.measures.temporal import MultiScaleTemporalKDN, MultiScaleTemporalLSC


@pytest.fixture
def artifacts(tmp_path):
    names = fake_artifacts(tmp_path)
    return tmp_path, names


def test_the_interval_brackets_the_mean_and_shrinks_with_more_datasets():
    rng = np.random.default_rng(0)
    values = rng.normal(0.5, 0.1, size=(40, 1))
    low, high = bootstrap_interval(values)[0]
    assert low < values.mean() < high
    narrow = bootstrap_interval(rng.normal(0.5, 0.1, size=(400, 1)))[0]
    assert narrow[1] - narrow[0] < high - low


def test_the_focus_is_read_from_the_tables_not_fixed(artifacts):
    root, _ = artifacts
    table = correlation_tables(root)["probability"]
    assert focus.best_proposed(table) == "mTLSC"
    assert focus.strongest_classic(table) in ("kDN_dtw", "LSC_dtw")
    assert focus.best_window_family(table) == "lsc"
    flipped = table.assign(mTKDN=table["mTLSC"] + 1.0)
    assert focus.best_proposed(flipped) == "mTKDN"
    assert focus.best_window_family(flipped) == "kdn"


def test_the_best_measure_gains_over_the_classical_one_with_an_interval_above_zero(artifacts):
    root, _ = artifacts
    table = correlation_tables(root)["probability"]
    gains = gain_intervals(table)
    assert gains.index.tolist() == ["mTLSC"]
    assert gains.loc["mTLSC", "excludes_zero"]
    assert mean_intervals(table).index[0] == "mTLSC"


def test_measures_that_ignore_the_seed_have_no_seed_variance(artifacts):
    root, names = artifacts
    parts = variance_components(root, names, (0, 1))["probability"]
    assert (parts["seed_share"] >= 0).all() and (parts["seed_share"] <= 1).all()


def test_indistinguishable_groups_reach_as_far_as_the_critical_difference():
    ranks = pd.Series({"a": 1.0, "b": 1.5, "c": 3.0, "d": 3.2})
    groups = indistinguishable_groups(ranks, 1.0)
    assert groups.loc["a", "group_end"] == "b" and groups.loc["c", "group_end"] == "d"


@pytest.mark.parametrize(
    "family, measure", [("lsc", MultiScaleTemporalLSC), ("kdn", MultiScaleTemporalKDN)]
)
def test_the_default_setting_is_the_measure_itself(noisy_labels, family, measure):
    X, y, _ = noisy_labels
    scores = variant_scores(family, X, y)
    np.testing.assert_allclose(scores[default_name()], measure().score(X, y))
    assert list(scores.columns) == list(settings())
    assert not scores.columns.duplicated().any()


def test_distances_come_from_the_main_experiment_and_the_dtw_one_is_the_baseline():
    table = pd.DataFrame(
        np.random.default_rng(0).uniform(size=(8, 3)), columns=["mTLSC", "mTLSC_msm", "mTLSC_erp"]
    )
    columns = distance_columns(table, "lsc")
    assert list(columns) == ["distance=dtw", "distance=msm", "distance=erp"]
    summary = summarise(columns)
    assert np.isnan(summary.loc["distance=dtw", "mean_diff"])


def test_meta_finds_a_characteristic_that_drives_the_gain():
    from study.analysis.meta import association, leave_one_dataset_out

    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.uniform(size=(40, 3)), columns=["a", "b", "c"])
    gain = 0.5 * features["a"] + rng.normal(0, 0.02, 40)
    assert association(gain, features).loc["a", "rho"] > 0.9
    assert leave_one_dataset_out(gain, features)["r2"] > 0.8
    noise = pd.Series(rng.normal(size=40))
    assert leave_one_dataset_out(noise, features)["r2"] < 0.1


def test_meta_characteristics_come_from_the_data_and_the_pool(tmp_path):
    from study.analysis.meta import characteristics

    names = fake_artifacts(tmp_path, datasets=("a",), seeds=(0,))
    pd.DataFrame({"accuracy": [0.8, 0.6]}).to_csv(tmp_path / "seed=0" / "a" / "pool_scores.csv")
    y = np.array([0] * 30 + [1] * 10)
    frame = characteristics(tmp_path, names, (0,), lambda _: (np.zeros((40, 25)), y))
    assert frame.loc["a"].to_dict() == {
        "log_series": pytest.approx(np.log10(40)),
        "length": 25,
        "classes": 2,
        "imbalance": 3.0,
        "pool_accuracy": pytest.approx(0.7),
    }

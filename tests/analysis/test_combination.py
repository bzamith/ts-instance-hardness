import numpy as np
import pytest
from fake_artifacts import fake_artifacts

from tsihm.analysis.combination import (
    Runs,
    greedy_selection,
    held_out_combinations,
    measure_clusters,
    pearson,
    unit_ranks,
)


def test_unit_ranks_span_zero_to_one_and_share_ties():
    ranks = unit_ranks(np.array([[10.0], [20.0], [20.0], [30.0]]))[:, 0]
    np.testing.assert_allclose(ranks, [0.0, 0.5, 0.5, 1.0])


def test_pearson_gives_nan_for_a_constant_column():
    columns = np.column_stack([np.arange(5.0), np.ones(5)])
    result = pearson(columns, np.arange(5.0))
    assert result[0] == pytest.approx(1.0) and np.isnan(result[1])


def test_greedy_selection_starts_with_the_informative_measure():
    rng = np.random.default_rng(0)
    target = rng.uniform(size=80)
    R = np.column_stack(
        [rng.uniform(size=80), target + rng.normal(0, 0.05, 80), rng.uniform(size=80)]
    )
    assert greedy_selection([(R, target)] * 3, 2)[0] == 1


def test_combinations_are_judged_on_datasets_they_were_not_chosen_on(tmp_path):
    names = fake_artifacts(tmp_path)
    runs = Runs(tmp_path, names, (0, 1))
    table = held_out_combinations(runs, "probability")
    assert list(table.index) == names
    assert {"best_single", "top_3", "greedy_5", "stacking"} <= set(table)
    assert table["best_single"].mean() > 0.5


def test_clusters_put_a_measure_with_its_copy_together(tmp_path):
    names = fake_artifacts(tmp_path, datasets=("a", "b", "c"), seeds=(0,))
    import pandas as pd

    for name in names:
        path = tmp_path / "seed=0" / name / "measures.csv"
        frame = pd.read_csv(path)
        frame["copy"] = frame["mTLSC"] * 2 + 1
        frame.to_csv(path, index=False)
    clusters = measure_clusters(Runs(tmp_path, names, (0,)))
    assert clusters.loc["copy", "cluster"] == clusters.loc["mTLSC", "cluster"]
    assert clusters.loc["kDN_dtw", "cluster"] != clusters.loc["mTLSC", "cluster"]

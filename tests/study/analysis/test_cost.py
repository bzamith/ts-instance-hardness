import pandas as pd
import pytest

from study.analysis.cost import cost_table, seconds_by_group


def write_run(root, seed, dataset, pool, classic, new):
    folder = root / f"seed={seed}" / dataset
    folder.mkdir(parents=True)
    pd.DataFrame({"seconds": [pool, pool]}, index=["a", "b"]).rename_axis("model").to_csv(
        folder / "pool_timings.csv"
    )
    pd.Series({"kDN_dtw": classic, "mTLSC": new}, name="seconds").rename_axis("measure").to_csv(
        folder / "timings.csv"
    )


def test_a_run_is_split_into_the_pool_the_classical_and_the_new_measures(tmp_path):
    write_run(tmp_path, 0, "toy", pool=10.0, classic=2.0, new=3.0)
    assert seconds_by_group(tmp_path, "toy", 0) == {"pool": 20.0, "classic": 2.0, "new": 3.0}


def test_each_dataset_gets_the_mean_and_the_spread_over_seeds(tmp_path):
    write_run(tmp_path, 0, "toy", pool=10.0, classic=2.0, new=3.0)
    write_run(tmp_path, 1, "toy", pool=20.0, classic=2.0, new=5.0)
    table = cost_table(tmp_path, ["toy"], (0, 1))
    assert table.loc["toy", "pool_mean"] == pytest.approx(30.0)
    assert table.loc["toy", "pool_sd"] == pytest.approx(14.142, abs=1e-3)
    assert table.loc["toy", "classic_sd"] == 0.0
    assert table.loc["toy", "new_mean"] == pytest.approx(4.0)

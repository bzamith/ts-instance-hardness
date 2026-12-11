import numpy as np
import pandas as pd

from tsihm.analysis.report import compare
from tsihm.evaluation import leave_one_out_best


def test_leave_one_out_comparator_never_sees_the_held_out_dataset():
    table = pd.DataFrame({"a": [0.9, 0.1, 0.1], "b": [0.5, 0.5, 0.5]}, index=["d1", "d2", "d3"])
    chosen = leave_one_out_best(table, ["a", "b"])
    # on d1, "a" looks weak elsewhere (0.1), so "b" is picked; on d2/d3 "a" wins on the rest
    assert chosen["d1"] == 0.5 and chosen["d2"] == 0.1


def test_compare_separates_families_and_tests_against_classic():
    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        {
            "kDN_dtw": rng.uniform(0.3, 0.5, 12),
            "N2_dtw": rng.uniform(0.2, 0.4, 12),
            "MV": rng.uniform(-0.1, 0.1, 12),
            "TKDN": rng.uniform(0.6, 0.8, 12),
            "SMC": rng.uniform(0.0, 0.2, 12),
        },
        index=[f"ds{i}" for i in range(12)],
    )
    result = compare(table)
    assert result["summary"].loc["TKDN", "family"] == "raw"
    assert result["summary"].loc["kDN_dtw", "family"] == "classic"
    assert result["vs_classic"].loc["TKDN", "mean_diff"] > 0
    assert result["vs_classic"].loc["TKDN", "p_holm"] < 0.05
    assert result["vs_classic"].loc["SMC", "mean_diff"] < 0


def test_leave_one_out_comparator_tolerates_undefined_candidates():
    table = pd.DataFrame(
        {"a": [0.9, np.nan, 0.8, 0.7], "b": [0.5, 0.4, np.nan, 0.5], "c": [np.nan] * 4},
        index=["d1", "d2", "d3", "d4"],
    )
    chosen = leave_one_out_best(table, ["a", "b", "c"])
    assert chosen.notna().all()
    assert chosen["d2"] == 0.4  # "a" is undefined there, so only "b" can be the comparator

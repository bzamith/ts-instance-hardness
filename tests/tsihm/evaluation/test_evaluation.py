import numpy as np
import pandas as pd
import pytest

from tsihm.evaluation import (
    CorrelationStudy,
    friedman_nemenyi,
    holm_adjust,
    paired_comparison,
    rank_biserial,
    spearman_against_reference,
)


def test_spearman_marks_constant_measures_as_nan():
    frame = pd.DataFrame({"flat": np.ones(10), "rising": np.arange(10.0)})
    rho = spearman_against_reference(frame, np.arange(10.0))
    assert np.isnan(rho["flat"]) and rho["rising"] == pytest.approx(1.0)


def test_holm_is_monotone_and_bounded():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])


def test_rank_biserial_extremes():
    assert rank_biserial([1, 2, 3]) == 1.0
    assert rank_biserial([-1, -2]) == -1.0
    assert rank_biserial([0, 0]) == 0.0


def test_friedman_ranks_the_consistently_best_method_first():
    rng = np.random.default_rng(0)
    base = rng.uniform(size=(12, 1))
    table = pd.DataFrame({"a": base[:, 0], "b": base[:, 0] + 0.3, "c": base[:, 0] + 0.6})
    result = friedman_nemenyi(table)
    assert list(result.average_ranks.index) == ["a", "b", "c"] and result.significant


def test_study_summary_and_ranks():
    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        {
            "good": rng.uniform(0.6, 0.9, 10),
            "mid": rng.uniform(0.2, 0.5, 10),
            "bad": rng.uniform(-0.2, 0.1, 10),
        }
    )
    study = CorrelationStudy(table)
    assert study.summary().index[0] == "good"
    assert study.ranks().average_ranks.index[0] == "good"
    comparison = paired_comparison(table, ["mid", "bad"], baseline="good")
    assert (comparison["mean_diff"] < 0).all() and (comparison["p_holm"] >= comparison["p"]).all()

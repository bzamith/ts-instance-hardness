import numpy as np
import pandas as pd
import pytest

from tsihm.analysis.rank_metrics import METRICS, ndcg_at, precision_at, run_metrics
from tsihm.analysis.runs import top_set


def test_top_set_splits_the_slots_among_tied_series():
    inclusion = top_set(np.array([5.0, 3.0, 3.0, 3.0, 1.0]), 2)
    np.testing.assert_allclose(inclusion, [1.0, 1 / 3, 1 / 3, 1 / 3, 0.0])
    assert inclusion.sum() == pytest.approx(2)


def test_a_perfect_measure_scores_one_and_a_reversed_one_zero():
    reference = np.arange(100, dtype=float)
    assert precision_at(reference, reference, 0.1) == 1.0
    assert ndcg_at(reference, reference, 0.1) == pytest.approx(1.0)
    assert precision_at(-reference, reference, 0.1) == 0.0
    assert ndcg_at(-reference, reference, 0.1) < 0.1


def test_a_constant_measure_gets_the_chance_level_whatever_the_order():
    reference = np.arange(100, dtype=float)
    assert precision_at(np.zeros(100), reference, 0.1) == pytest.approx(0.1)


def test_tied_reference_does_not_reward_the_order_of_the_file():
    reference = np.r_[
        np.ones(50), np.zeros(50)
    ]  # 50 hard, 50 easy, nothing to tell hard ones apart
    a = precision_at(np.arange(100, dtype=float), reference, 0.1)
    b = precision_at(np.arange(100, dtype=float)[::-1].copy(), reference, 0.1)
    # ten of the fifty hard series are the reference's top ten, any ten of them equally likely
    assert a == pytest.approx(0.0) and b == pytest.approx(0.2)


def test_degenerate_columns_give_nan_not_an_error():
    measures = pd.DataFrame({"flat": np.ones(40), "ok": np.arange(40, dtype=float)})
    result = run_metrics(measures, np.arange(40, dtype=float))
    assert set(result) == set(METRICS)
    assert all(np.isnan(result[m]["flat"]) for m in METRICS)
    assert result["tau"]["ok"] == pytest.approx(1.0)

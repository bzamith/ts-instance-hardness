import numpy as np
import pytest

from helpers import flipped_vs_rest
from tsihm.measures.temporal import (
    ShapeletConflict,
    shapelet_conflict_score,
)
from tsihm.measures.temporal.model.shapelet_conflict import subsequence_distance, znormalize


def test_subsequence_distance_is_zero_for_an_embedded_pattern():
    rng = np.random.default_rng(0)
    series = rng.normal(size=60)
    pattern = znormalize(series[20:35])
    assert subsequence_distance(series, pattern)[0] == pytest.approx(0.0, abs=1e-6)


def test_subsequence_distance_is_invariant_to_scale_and_offset():
    rng = np.random.default_rng(1)
    series = rng.normal(size=60)
    pattern = znormalize(series[10:25])
    np.testing.assert_allclose(
        subsequence_distance(series, pattern),
        subsequence_distance(3 * series + 7, pattern),
        atol=1e-8,
    )


def test_smc_orders_clear_conflicted_and_misleading_series():
    rng = np.random.default_rng(2)
    motif_a, motif_b = rng.normal(size=12), rng.normal(size=12)

    def series(*placed):
        x = rng.normal(0, 0.05, 50)
        for start, motif in placed:
            x[start : start + 12] = motif + rng.normal(0, 0.15, 12)
        return x

    clear = shapelet_conflict_score(series((5, motif_a)), [motif_a], [motif_b])
    conflict = shapelet_conflict_score(series((5, motif_a), (30, motif_b)), [motif_a], [motif_b])
    misleading = shapelet_conflict_score(series((30, motif_b)), [motif_a], [motif_b])
    assert clear < 0.25
    assert conflict == pytest.approx(0.5, abs=0.15)
    assert misleading > 0.6


def test_smc_without_opposing_shapelets_is_not_conflicted():
    assert shapelet_conflict_score(np.sin(np.arange(40.0)), [np.arange(8.0)], []) == 0.0


def test_smc_scores_flipped_labels_higher(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(ShapeletConflict().score(X, y), y, flipped)
    assert hard > easy

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from helpers import flipped_vs_rest
from tsihm.measures.temporal import (
    ShiftInvariantTemporalKDN,
    ShiftInvariantTemporalN2,
    TemporalKDN,
)
from tsihm.measures.temporal.neighborhood.shift_invariant import neighbour_windows
from tsihm.measures.temporal.neighborhood.temporal_kdn import window_starts


def naive_neighbour_windows(X, y, window, k, query_stride, candidate_stride):
    """The same computation without chunking or float32, one series at a time."""
    n, length = X.shape

    def zn(w):
        sd = w.std(axis=-1, keepdims=True)
        return (w - w.mean(axis=-1, keepdims=True)) / np.where(sd > 1e-8, sd, 1.0)

    all_w = sliding_window_view(X, window, axis=1)
    starts = window_starts(length, window, query_stride)
    Q = zn(all_w[:, starts])
    C = zn(all_w[:, np.arange(0, length - window + 1, candidate_stride)])
    disagreement, margin = np.zeros((n, len(starts))), np.zeros((n, len(starts)))
    for i in range(n):
        others = [j for j in range(n) if j != i]
        pool = np.concatenate([C[j] for j in others])
        labels = np.concatenate([[y[j]] * C.shape[1] for j in others])
        for w, q in enumerate(Q[i]):
            d = np.sqrt(((pool - q) ** 2).sum(axis=1))
            nearest = np.argsort(d)[:k]
            disagreement[i, w] = (labels[nearest] != y[i]).mean()
            r = d[labels == y[i]].min() / (d[labels != y[i]].min() + 1e-12)
            margin[i, w] = 1 - 1 / (r + 1)
    return disagreement, margin


def test_shift_invariant_windows_match_a_naive_computation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 30))
    y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    fast = neighbour_windows(X, y, window=10, k=3, query_stride=5, candidate_stride=3)
    slow = naive_neighbour_windows(X, y, 10, 3, 5, 3)
    np.testing.assert_allclose(fast[0], slow[0], atol=1e-6)
    np.testing.assert_allclose(fast[1], slow[1], atol=2e-3)


def test_a_series_is_never_its_own_candidate():
    """With self among the candidates the nearest same-class window is at distance 0: margin 0."""
    X = np.random.default_rng(1).normal(size=(10, 40))
    y = np.repeat([0, 1], 5)
    _, margin, _ = neighbour_windows(X, y, 12, 3)
    assert (margin > 0).all()


def test_shift_invariant_profile_survives_a_moved_pattern_that_aligned_windows_lose():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 100)

    def pulse(sign):
        return sign * np.exp(-((t - rng.uniform(0.25, 0.75)) ** 2) / 0.002) + rng.normal(
            0, 0.05, 100
        )

    X = np.array([pulse(1) for _ in range(20)] + [pulse(-1) for _ in range(20)])
    y = np.repeat([0, 1], 20)
    aligned = TemporalKDN(window_size=20, stride=10, k=3).score(X, y).mean()
    invariant = ShiftInvariantTemporalKDN(window_fraction=0.2, k=3).score(X, y).mean()
    assert invariant < aligned


def test_shift_invariant_measures_flag_flipped_labels(noisy_labels):
    X, y, flipped = noisy_labels
    for measure in (ShiftInvariantTemporalKDN(), ShiftInvariantTemporalN2()):
        hard, easy = flipped_vs_rest(measure.score(X, y), y, flipped)
        assert hard > easy, measure.name
        assert measure.profile(X, y).shape == X.shape

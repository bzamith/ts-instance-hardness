import numpy as np
import pytest

from tsihm.measures.temporal import (
    TemporalKDN,
    temporal_kdn_profile,
)
from tsihm.measures.temporal.neighborhood.temporal_kdn import window_starts


def test_windows_cover_the_whole_series():
    starts = window_starts(length=50, window_size=12, stride=10)
    assert starts[0] == 0 and starts[-1] == 38
    covered = np.zeros(50, bool)
    for s in starts:
        covered[s : s + 12] = True
    assert covered.all()


def test_profile_has_series_length_and_summaries(clean):
    X, y = clean
    out = temporal_kdn_profile(X[0], X[1:], y[1:], window_size=10, stride=5, label=y[0])
    assert out["profile"].shape == (X.shape[1],)
    assert out["peak_hardness"] == out["profile"].max()
    assert out["accumulated_hardness"] == pytest.approx(out["profile"].mean())
    assert out["sparsity_ratio"] == pytest.approx((out["profile"] > 0.5).mean())


def test_batch_profile_matches_single_instance(clean):
    X, y = clean
    measure = TemporalKDN(window_size=12, stride=6, k=3)
    batch = measure.profile(X, y)
    i = 4
    keep = np.arange(len(y)) != i
    single = temporal_kdn_profile(X[i], X[keep], y[keep], 12, 6, 3, label=y[i])
    np.testing.assert_allclose(batch[i], single["profile"])


def test_profile_localises_the_conflict():
    """A series that follows its class except in one stretch is hard only there."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 60)
    a = np.sin(2 * np.pi * 2 * t)
    b = np.sign(np.sin(2 * np.pi * 5 * t))
    X = np.vstack([a + rng.normal(0, 0.05, (15, 60)), b + rng.normal(0, 0.05, (15, 60))])
    y = np.repeat([0, 1], 15)
    x = a.copy()
    x[30:50] = b[30:50]
    profile = temporal_kdn_profile(x, X, y, window_size=10, stride=2, k=5, label=0)["profile"]
    assert profile[32:48].mean() > profile[:25].mean()


def test_temporal_kdn_scores_flipped_labels_higher(noisy_labels):
    X, y, flipped = noisy_labels
    score = TemporalKDN().score(X, y)
    rest = np.setdiff1d(np.arange(len(y)), flipped)
    assert score[flipped].mean() > score[rest].mean()

import numpy as np
import pytest

from helpers import flipped_vs_rest
from tsihm.distances import DistanceCache
from tsihm.measures.classic import neighbors
from tsihm.measures.temporal import (
    MultiScaleTemporalKDN,
    MultiScaleTemporalLSC,
    TemporalKDN,
)
from tsihm.measures.temporal.neighborhood.multiscale_tkdn import window_sizes
from tsihm.measures.temporal.neighborhood.temporal_kdn import windowed_profile


def test_window_sizes_are_distinct_and_never_below_the_minimum():
    assert window_sizes(24, (0.05, 0.10, 0.20, 0.40)) == [4, 5, 10]
    assert window_sizes(200, (0.05, 0.10, 0.20, 0.40)) == [10, 20, 40, 80]


def test_mtkdn_blends_peak_and_mean_of_one_scale(clean):
    X, y = clean
    profile = TemporalKDN(window_size=window_sizes(X.shape[1], (0.2,))[0]).profile(X, y)
    expected = 0.3 * profile.max(axis=1) + 0.7 * profile.mean(axis=1)
    np.testing.assert_allclose(MultiScaleTemporalKDN((0.2,), alpha=0.3).score(X, y), expected)


def test_mtkdn_scores_flipped_labels_higher(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(MultiScaleTemporalKDN().score(X, y), y, flipped)
    assert hard > easy


def test_mtkdn_rejects_alpha_outside_unit_interval():
    with pytest.raises(ValueError):
        MultiScaleTemporalKDN(alpha=1.5)


def test_a_window_as_long_as_the_series_gives_the_plain_dtw_lsc(clean):
    X, y = clean
    profile = windowed_profile(X, y, X.shape[1], 1, neighbors.lsc)
    expected = neighbors.lsc(DistanceCache(X).matrix("dtw"), y)
    np.testing.assert_allclose(profile, np.tile(expected[:, None], (1, X.shape[1])), atol=1e-9)


def test_profile_has_the_series_length_and_stays_in_the_unit_interval(clean):
    X, y = clean
    profile = MultiScaleTemporalLSC().profile_at(X, y, 12)
    assert profile.shape == X.shape
    assert profile.min() >= -1e-9 and profile.max() <= 1 + 1e-9


def test_mtlsc_blends_peak_and_mean_of_one_scale(clean):
    X, y = clean
    measure = MultiScaleTemporalLSC(fractions=(0.25,), alpha=0.3)
    profile = measure.profile_at(X, y, round(0.25 * X.shape[1]))
    np.testing.assert_allclose(
        measure.score(X, y), 0.3 * profile.max(axis=1) + 0.7 * profile.mean(axis=1)
    )


def test_mtlsc_scores_flipped_labels_higher(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(MultiScaleTemporalLSC().score(X, y), y, flipped)
    assert hard > easy


def test_names_and_validation():
    assert MultiScaleTemporalLSC().name == "mTLSC"
    assert MultiScaleTemporalLSC(local_measure="n2").name == "mTN2"
    with pytest.raises(ValueError):
        MultiScaleTemporalLSC(local_measure="nope")
    with pytest.raises(ValueError):
        MultiScaleTemporalLSC(alpha=2.0)

import numpy as np

from helpers import flipped_vs_rest
from tsihm.distances import DistanceCache
from tsihm.measures.classic import neighbors
from tsihm.measures.temporal import MultiResolutionHardness
from tsihm.measures.temporal.neighborhood.multiresolution import paa


def test_paa_averages_blocks_and_keeps_the_remainder():
    x = np.arange(10.0)[None]
    np.testing.assert_allclose(paa(x, 2), [[0.5, 2.5, 4.5, 6.5, 8.5]])
    np.testing.assert_allclose(paa(x, 4), [[1.0, 4.0, 7.5]])  # blocks [0-2], [3-5], [6-9]
    assert paa(x, 1).tolist() == x.tolist()


def test_a_single_full_resolution_is_the_plain_dtw_measure(clean):
    X, y = clean
    cache = DistanceCache(X)
    np.testing.assert_allclose(
        MultiResolutionHardness("lsc", factors=(1,)).score(X, y, cache),
        neighbors.lsc(cache.matrix("dtw"), y),
    )


def test_resolutions_that_leave_too_few_points_are_dropped(clean):
    X, y = clean  # 48 points: factor 8 leaves 6 < 8
    cache = DistanceCache(X)
    both = MultiResolutionHardness("lsc", factors=(1, 2, 8)).score(X, y, cache)
    without = MultiResolutionHardness("lsc", factors=(1, 2)).score(X, y, cache)
    np.testing.assert_allclose(both, without)


def test_multiresolution_flags_flipped_labels(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(MultiResolutionHardness("lsc").score(X, y), y, flipped)
    assert hard > easy

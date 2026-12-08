import numpy as np
import pytest

from helpers import flipped_vs_rest
from tsihm.distances import DistanceCache
from tsihm.measures.classic import neighbors
from tsihm.measures.temporal import GraphDiffusion
from tsihm.measures.temporal.neighborhood.diffusion import diffusion_hardness


def test_diffusion_matches_the_explicit_walk_series():
    rng = np.random.default_rng(0)
    n, k, alpha = 12, 3, 0.6
    neighbors_ = np.array(
        [rng.choice(np.delete(np.arange(n), i), k, replace=False) for i in range(n)]
    )
    y = rng.integers(0, 2, n)
    P = np.zeros((n, n))
    P[np.repeat(np.arange(n), k), neighbors_.ravel()] = 1 / k
    R, power = np.zeros((n, n)), np.eye(n)
    for t in range(1, 300):
        power = power @ P
        R += (1 - alpha) * alpha ** (t - 1) * power
    np.fill_diagonal(R, 0)
    R /= R.sum(axis=1, keepdims=True)
    expected = (R * (y[:, None] != y[None, :])).sum(axis=1)
    np.testing.assert_allclose(diffusion_hardness(neighbors_, y, alpha), expected, atol=1e-8)


def test_diffusion_with_a_vanishing_reach_is_kdn(clean):
    X, y = clean
    cache = DistanceCache(X)
    result = GraphDiffusion(k=5, alpha=1e-9).score(X, y, cache)
    np.testing.assert_allclose(result, neighbors.kdn(cache.neighborhood("dtw"), y, 5), atol=1e-6)


def test_diffusion_validation_and_flipped_labels(noisy_labels):
    with pytest.raises(ValueError):
        GraphDiffusion(alpha=1.0)
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(GraphDiffusion().score(X, y), y, flipped)
    assert hard > easy

import numpy as np

from helpers import flipped_vs_rest
from tsihm.distances import DistanceCache, rocket_features
from tsihm.measures.temporal import (
    HybridN2,
    RocketSpaceKDN,
)


def test_rocket_features_are_unit_rows_and_deterministic(clean):
    X, _ = clean
    a = rocket_features(X[:20], n_kernels=500)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-8)
    np.testing.assert_allclose(a, rocket_features(X[:20], n_kernels=500))


def test_rocket_neighbourhood_is_available_through_the_cache(clean):
    X, _ = clean
    cache = DistanceCache(X)
    D = cache.matrix("rocket")
    assert D.shape == (len(X), len(X))
    np.testing.assert_allclose(D, D.T, atol=1e-6)
    assert cache.neighborhood("rocket").order.shape == (len(X), len(X) - 1)


def test_kdn_rocket_scores_flipped_labels_higher(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(RocketSpaceKDN().score(X, y), y, flipped)
    assert hard > easy


def test_hybrid_n2_exceeds_one_for_instances_nearer_to_the_other_class(noisy_labels):
    X, y, flipped = noisy_labels
    score = HybridN2().score(X, y)
    assert np.isfinite(score).all() and (score >= 0).all()
    hard, easy = flipped_vs_rest(score, y, flipped)
    assert hard > easy and hard > 1.0

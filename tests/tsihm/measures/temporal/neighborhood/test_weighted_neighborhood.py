import numpy as np
import pytest

from helpers import flipped_vs_rest
from tsihm.distances import DistanceCache
from tsihm.measures.temporal import WeightedNeighborhoodEntropy
from tsihm.measures.temporal.neighborhood.weighted_neighborhood import (
    neighbour_class_distribution,
    normalized_entropy,
)


def test_entropy_is_zero_for_a_pure_neighbourhood_and_one_for_a_uniform_one():
    pure = np.array([[1.0, 0.0]])
    uniform = np.array([[0.5, 0.5]])
    assert normalized_entropy(pure)[0] == 0.0
    assert normalized_entropy(uniform)[0] == pytest.approx(1.0)


def test_closer_neighbours_weigh_more():
    labels = np.array([[0, 1]])
    near_foe = neighbour_class_distribution(labels, np.array([[2.0, 0.1]]), 2, scale=1.0)
    near_friend = neighbour_class_distribution(labels, np.array([[0.1, 2.0]]), 2, scale=1.0)
    assert near_foe[0, 1] > 0.5 > near_friend[0, 1]
    np.testing.assert_allclose(near_foe.sum(), 1.0)


def test_entropy_ignores_the_own_label_but_own_class_variant_does_not():
    """An instance whose neighbours are all of the other class: entropy 0, own-class score 1."""
    X = np.vstack([np.zeros((6, 8)) + np.arange(6)[:, None] * 0.01, np.ones((6, 8))])
    y = np.array([0] * 6 + [1] * 6)
    y_flipped = y.copy()
    y_flipped[0] = 1
    cache = DistanceCache(X)
    entropy = WeightedNeighborhoodEntropy(k=3, target="entropy").score(X, y_flipped, cache)
    own = WeightedNeighborhoodEntropy(k=3, target="own_class").score(X, y_flipped, cache)
    assert entropy[0] < 0.2 and own[0] > 0.9


def test_wdne_own_class_scores_flipped_labels_higher(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(
        WeightedNeighborhoodEntropy(target="own_class").score(X, y), y, flipped
    )
    assert hard > easy


def test_wdne_names_and_validation():
    assert WeightedNeighborhoodEntropy(target="entropy").name == "wDNE"
    assert WeightedNeighborhoodEntropy(target="own_class").name == "wDNE_own"
    with pytest.raises(ValueError):
        WeightedNeighborhoodEntropy(target="nope")

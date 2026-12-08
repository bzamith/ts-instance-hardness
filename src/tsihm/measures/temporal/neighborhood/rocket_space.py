r"""Hardness in the space where modern classifiers work (MiniRocket).

ROCKET-style classifiers do not separate classes in the raw space, but on features of many random
convolutions. Here neighbourhood measures are computed on that representation (standardised
MiniRocket features, rows normalised, so Euclidean distance ranks like cosine):

* ``kDN_ROCKET``: kDN in the MiniRocket space.
* ``Hybrid_N2``: the N2 ratio :math:`d(x, NLN) / d(x, NUN)` averaged over the DTW and MiniRocket
  spaces. A ratio above 1 means the nearest unlike neighbour is closer than the nearest like
  one, so the instance would be misclassified by 1-NN; the ratio is not capped.

The transform is unsupervised and reads no labels. A ROCKET classifier is a member of the default
pool, so these measures partly look at the same representation the reference does; a pool without
that member is the fair check.
"""

from __future__ import annotations

import numpy as np

from ....distances import DistanceCache
from ...base import BaseTSMeasure
from ...classic.neighbors import kdn, nearest_friend_and_enemy


class RocketSpaceKDN(BaseTSMeasure):
    """:math:`kDN_{ROCKET}`."""

    name = "kDN_ROCKET"
    axis = "transformed"

    def __init__(self, k: int = 5):
        self.k = k

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        cache = cache if cache is not None else DistanceCache(X)
        return kdn(cache.neighborhood("rocket"), y, self.k)


def n2_ratio(D: np.ndarray, y: np.ndarray, epsilon: float) -> np.ndarray:
    """``d(x, NLN) / (d(x, NUN) + epsilon)``; zero for a class of one instance."""
    friend, enemy = nearest_friend_and_enemy(D, y)
    return np.where(np.isinf(friend), 0.0, friend) / (enemy + epsilon)


class HybridN2(BaseTSMeasure):
    """Mean N2 ratio over the DTW and MiniRocket spaces."""

    name = "Hybrid_N2"
    axis = "transformed"

    def __init__(self, epsilon: float = 1e-8):
        self.epsilon = epsilon

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        cache = cache if cache is not None else DistanceCache(X)
        return np.mean(
            [n2_ratio(cache.matrix(m), y, self.epsilon) for m in ("dtw", "rocket")], axis=0
        )

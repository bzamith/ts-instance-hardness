r"""Bad hubness :math:`IH_{hub}`.

A *bad hub* is a series that keeps appearing in the k-nearest-neighbour lists of series of
**other** classes, attracting errors:

.. math::
    IH_{hub}(x) = \frac{N_k^-(x)}{N_k^+(x) + N_k^-(x) + \epsilon}

:math:`N_k^+(x)` counts the neighbour lists of same-class series that contain ``x`` and
:math:`N_k^-(x)` those of other classes. A series no one lists as a neighbour scores 0.
"""

from __future__ import annotations

import numpy as np

from ....distances import DistanceCache, Metric, suffixed
from ...base import BaseTSMeasure


def _hubness(knn_graph_indices: np.ndarray, y: np.ndarray, epsilon: float) -> np.ndarray:
    n, k = knn_graph_indices.shape
    listed = knn_graph_indices.ravel()
    listing_class = np.repeat(y, k)
    agrees = listing_class == y[listed]
    good = np.bincount(listed[agrees], minlength=n)
    bad = np.bincount(listed[~agrees], minlength=n)
    return bad / (good + bad + epsilon)


def bad_hubness_score(
    target_idx: int, knn_graph_indices: np.ndarray, y_train: np.ndarray, epsilon: float = 1e-8
) -> float:
    """Bad hubness of one instance, given the kNN graph of the whole set.

    ``knn_graph_indices[i]`` lists the neighbours of instance ``i`` (itself excluded).
    """
    return float(_hubness(np.asarray(knn_graph_indices), np.asarray(y_train), epsilon)[target_idx])


class BadHubness(BaseTSMeasure):
    """Dataset-level :math:`IH_{hub}` over the kNN graph of a metric (DTW by default)."""

    name = "IH_hub"
    axis = "raw"

    def __init__(self, k: int = 5, metric: Metric = "dtw", epsilon: float = 1e-8):
        self.k = k
        self.metric = metric
        self.name = suffixed("IH_hub", metric)
        self.epsilon = epsilon

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        cache = cache if cache is not None else DistanceCache(X)
        return _hubness(cache.neighborhood(self.metric).knn(self.k), np.asarray(y), self.epsilon)

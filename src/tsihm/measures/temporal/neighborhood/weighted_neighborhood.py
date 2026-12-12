r"""Distance-weighted neighbourhood uncertainty (wDNE).

kDN counts neighbours of another class, so a foe glued to the instance weighs as much as one at
the edge of the radius. Here each of the ``k`` nearest neighbours gets a weight that decays with
distance, :math:`w_j = \exp(-d(x, x_j) / s)`, and the class distribution of the neighbourhood is

.. math::
    P(c \mid x) = \frac{\sum_{j: y_j = c} w_j}{\sum_{j=1}^{k} w_j}

``s`` is the median distance to the ``k``-th neighbour over the dataset, which makes the decay
independent of the scale of the metric. Two scores are derived:

* ``target="entropy"``: the normalised Shannon entropy of :math:`P(\cdot \mid x)`. It
  does not read the label of ``x``: an instance surrounded only by another class has entropy 0,
  however hard it is.
* ``target="own_class"``: :math:`1 - P(y(x) \mid x)`, a soft kDN. It does read the label.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from ....distances import DistanceCache, Metric, suffixed
from ...base import BaseTSMeasure

Target = Literal["entropy", "own_class"]


def neighbour_class_distribution(
    labels: np.ndarray, distances: np.ndarray, n_classes: int, scale: float
) -> np.ndarray:
    """Weighted class distribution of each neighbourhood, shape ``(n, n_classes)``."""
    weights = np.exp(-distances / scale)
    total = np.maximum(weights.sum(axis=1), 1e-12)
    return np.stack(
        [(weights * (labels == c)).sum(axis=1) / total for c in range(n_classes)], axis=1
    )


def normalized_entropy(distribution: np.ndarray) -> np.ndarray:
    """Shannon entropy divided by its maximum, ``log(n_classes)``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(distribution > 0, distribution * np.log(distribution), 0.0)
    return -terms.sum(axis=1) / np.log(distribution.shape[1])


class WeightedNeighborhoodEntropy(BaseTSMeasure):
    """Dataset-level wDNE."""

    axis = "raw"

    def __init__(self, k: int = 5, metric: Metric = "dtw", target: Target = "entropy"):
        if target not in ("entropy", "own_class"):
            raise ValueError(f"target must be 'entropy' or 'own_class', got {target!r}")
        self.k = k
        self.metric = metric
        self.target = target
        self.name = suffixed("wDNE" if target == "entropy" else "wDNE_own", metric)

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        cache = cache if cache is not None else DistanceCache(X)
        neighborhood = cache.neighborhood(self.metric)
        k = min(self.k, neighborhood.order.shape[1])
        distances = neighborhood.distance[:, :k]
        scale = float(np.median(distances[:, -1])) or 1.0

        n_classes = int(y.max()) + 1
        distribution = neighbour_class_distribution(
            y[neighborhood.order[:, :k]], distances, n_classes, scale
        )
        if self.target == "entropy":
            return normalized_entropy(distribution)
        return 1.0 - distribution[np.arange(len(y)), y]

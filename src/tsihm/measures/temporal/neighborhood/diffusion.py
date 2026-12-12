r"""Label diffusion over the neighbour graph.

kDN looks one step away. Here a random walk with restart is run on the directed kNN graph (DTW,
``k`` neighbours, uniform weights, transition matrix :math:`P`), and the hardness of a series is the
share of the walk's mass that lands on series of another class. The expected visit distribution after
at least one step is

.. math::
    R = (1 - \alpha) \sum_{t \ge 1} \alpha^{t-1} P^t = (1 - \alpha)\, P\, (I - \alpha P)^{-1},

so a larger :math:`\alpha` reaches further, and a series inside a pure cluster that borders another
class is only hard when the walk can cross. The mass that returns to the series itself is removed and
the rest renormalised, so its own node is never its own evidence.
"""

from __future__ import annotations

import numpy as np

from ....distances import DistanceCache, Metric, suffixed
from ...base import BaseTSMeasure


def diffusion_hardness(neighbors: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Share of the leave-self-out walk distribution that falls on other classes.

    ``neighbors[i]`` lists the out-neighbours of node ``i`` (itself excluded).
    """
    n, k = neighbors.shape
    P = np.zeros((n, n))
    P[np.repeat(np.arange(n), k), neighbors.ravel()] = 1.0 / k
    R = (1.0 - alpha) * P @ np.linalg.solve(np.eye(n) - alpha * P, np.eye(n))
    np.fill_diagonal(R, 0.0)
    total = R.sum(axis=1, keepdims=True)
    R = np.divide(R, total, out=np.zeros_like(R), where=total > 0)
    return (R * (y[:, None] != y[None, :])).sum(axis=1)


class GraphDiffusion(BaseTSMeasure):
    """Dataset-level label diffusion."""

    name = "Diffusion"
    axis = "raw"

    def __init__(self, k: int = 5, alpha: float = 0.7, metric: Metric = "dtw"):
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.k = k
        self.alpha = alpha
        self.metric = metric
        self.name = suffixed("Diffusion", metric)

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        cache = cache if cache is not None else DistanceCache(X)
        return diffusion_hardness(cache.neighborhood(self.metric).knn(self.k), y, self.alpha)

r"""Intraclass elasticity :math:`\Delta E_{intra}`.

How much warping a series needs to align with its own class. If DTW is much smaller than the
Euclidean distance to the nearest like neighbour (NLN), the series is hard only because of a
phase shift:

.. math::
    \Delta E_{intra}(x) = 1 - \frac{d_{DTW}(x, NLN(x))}{d_{Euc}(x, NLN(x)) + \epsilon}

The NLN is the nearest same-class series under DTW. Values lie in ``[0, 1]``; the closer to 1,
the more of the distance to its class is explained by time warping.
"""

from __future__ import annotations

import numpy as np

from ....distances import DistanceCache, pairwise
from ...base import BaseTSMeasure


def _elasticity(dtw: np.ndarray, euclidean: np.ndarray, epsilon: float) -> np.ndarray:
    # Identical series need no warping; dividing by epsilon would call them maximally elastic.
    ratio = np.where(euclidean > epsilon, dtw / (euclidean + epsilon), 1.0)
    return np.clip(1.0 - ratio, 0.0, 1.0)


def intraclass_elasticity(x: np.ndarray, X_same_class: np.ndarray, epsilon: float = 1e-8) -> float:
    """Elasticity of ``x`` with respect to its nearest like neighbour in ``X_same_class``."""
    if len(X_same_class) == 0:
        return 0.0
    dtw = pairwise(x[None], X_same_class, "dtw")[0]
    nearest = dtw.argmin()
    euclidean = pairwise(x[None], X_same_class[nearest : nearest + 1], "euclidean")[0]
    return float(_elasticity(dtw[nearest : nearest + 1], euclidean, epsilon)[0])


class IntraclassElasticity(BaseTSMeasure):
    """Dataset-level :math:`\\Delta E_{intra}`, leave-one-out."""

    name = "DE_intra"
    axis = "raw"

    def __init__(self, epsilon: float = 1e-8):
        self.epsilon = epsilon

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        cache = cache if cache is not None else DistanceCache(X)
        dtw, euclidean = cache.matrix("dtw"), cache.matrix("euclidean")

        same = (y[:, None] == y[None, :]) & ~np.eye(len(y), dtype=bool)
        nearest = np.where(same, dtw, np.inf).argmin(axis=1)
        rows = np.arange(len(y))
        scores = _elasticity(dtw[rows, nearest], euclidean[rows, nearest], self.epsilon)
        return np.where(same.any(axis=1), scores, 0.0)

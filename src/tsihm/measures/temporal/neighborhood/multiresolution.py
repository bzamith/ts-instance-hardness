r"""Multi-resolution neighbourhood hardness.

A confusion can live at the coarse shape of the series or in its fine detail. The series is reduced
by piecewise aggregate approximation (PAA) by factors 1, 2, 4, 8, ... (as long as at least
``min_length`` points remain), a local measure (kDN, LSC or N2) is computed on the DTW distances at
every resolution, and the scores are averaged. Coarse resolutions also average out noise, so the
measure is expected to hold up better than the full-resolution one as noise grows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from ....distances import DistanceCache, Neighborhood, pairwise
from ...base import BaseTSMeasure
from ...classic import neighbors

LOCAL_MEASURES = ("kdn", "lsc", "n2")


def paa(X: np.ndarray, factor: int) -> np.ndarray:
    """Mean of consecutive blocks of about ``factor`` points; the last block may be shorter."""
    length = X.shape[1]
    segments = int(np.ceil(length / factor))
    edges = np.linspace(0, length, segments + 1).astype(int)
    return np.add.reduceat(X, edges[:-1], axis=1) / np.diff(edges)


class MultiResolutionHardness(BaseTSMeasure):
    """Mean of a local DTW measure over several PAA resolutions, leave-one-out."""

    axis = "raw"

    def __init__(
        self,
        local_measure: Literal["kdn", "lsc", "n2"] = "lsc",
        factors: Sequence[int] = (1, 2, 4, 8),
        min_length: int = 8,
        k: int = 5,
    ):
        if local_measure not in LOCAL_MEASURES:
            raise ValueError(
                f"local_measure must be one of {LOCAL_MEASURES}, got {local_measure!r}"
            )
        self.local_measure = local_measure
        self.factors = tuple(factors)
        self.min_length = min_length
        self.k = k
        self.name = f"MultiRes_{local_measure.upper() if local_measure != 'kdn' else 'kDN'}"

    def _local(self, D: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.local_measure == "kdn":
            return neighbors.kdn(Neighborhood.from_matrix(D), y, self.k)
        return (neighbors.lsc if self.local_measure == "lsc" else neighbors.n2)(D, y)

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        cache = cache if cache is not None else DistanceCache(X)
        usable = [f for f in self.factors if X.shape[1] / f >= self.min_length] or [1]
        scores = []
        for factor in usable:
            D = cache.matrix("dtw") if factor == 1 else pairwise(paa(X, factor), None, "dtw")
            scores.append(self._local(D, y))
        return np.mean(scores, axis=0)

r"""Consensus of several geometries.

DDS measured how much distances *disagree* about the nearest unlike neighbour, and tracked the pool
poorly. The consensus asks something else: how hard the series is on average over several metrics
that each see a different invariance: lock-step Euclidean, elastic DTW, its derivative version
(shape rather than level), the shape-based distance (shift) and the edit-style MSM and ERP. A series
that is hard under every geometry is hard; one that is hard under a single geometry is only
mismatched with it.

.. math::
    Consensus(x) = \frac{1}{|\mathcal{D}|} \sum_{d \in \mathcal{D}} h_d(x),

with :math:`h_d` kDN, LSC or N2 computed on the distance :math:`d`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from ....distances import DistanceCache, Metric
from ...base import BaseTSMeasure
from ...classic import neighbors

CONSENSUS_METRICS: tuple[Metric, ...] = ("euclidean", "dtw", "ddtw", "sbd", "msm", "erp")
LOCAL_MEASURES = ("kdn", "lsc", "n2")


class MultiMetricConsensus(BaseTSMeasure):
    """Mean of a local measure over several distances, leave-one-out."""

    axis = "raw"

    def __init__(
        self,
        local_measure: Literal["kdn", "lsc", "n2"] = "lsc",
        metrics: Sequence[Metric] = CONSENSUS_METRICS,
        k: int = 5,
    ):
        if local_measure not in LOCAL_MEASURES:
            raise ValueError(
                f"local_measure must be one of {LOCAL_MEASURES}, got {local_measure!r}"
            )
        self.local_measure = local_measure
        self.metrics = tuple(metrics)
        self.k = k
        self.name = {"kdn": "Consensus_kDN", "lsc": "Consensus_LSC", "n2": "Consensus_N2"}[
            local_measure
        ]

    def _local(self, cache: DistanceCache, metric: Metric, y: np.ndarray) -> np.ndarray:
        if self.local_measure == "kdn":
            return neighbors.kdn(cache.neighborhood(metric), y, self.k)
        function = neighbors.lsc if self.local_measure == "lsc" else neighbors.n2
        return function(cache.matrix(metric), y)

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        cache = cache if cache is not None else DistanceCache(X)
        return np.mean([self._local(cache, metric, y) for metric in self.metrics], axis=0)

"""Pairwise distances between univariate time series, and the neighbourhoods they induce.

Every neighbourhood measure reads the same few matrices, so they are computed once per
dataset and metric by :class:`DistanceCache` and shared.

DTW is reported as the square root of aeon's cost (a sum of squared differences), so that
DTW with a zero-width band equals the Euclidean distance and the two are directly
comparable. MSM and ERP are returned as aeon computes them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from aeon.distances import (
    ddtw_pairwise_distance,
    dtw_pairwise_distance,
    erp_pairwise_distance,
    euclidean_pairwise_distance,
    msm_pairwise_distance,
    sbd_pairwise_distance,
)
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.metrics.pairwise import euclidean_distances

Metric = Literal["euclidean", "dtw", "ddtw", "sbd", "msm", "erp", "rocket"]
#: One distance per family: lock-step (euclidean), warping (dtw), edit (msm), cross-correlation
#: (sbd) and warping on the derivative (ddtw). Every measure that reads a distance is computed under
#: each of them. "rocket" is a feature space, see below.
METRICS: tuple[Metric, ...] = ("euclidean", "dtw", "msm", "sbd", "ddtw")


def suffixed(stem: str, metric: Metric) -> str:
    """Column name of a distance-based measure: DTW, the reference distance, keeps the bare name."""
    return stem if metric == "dtw" else f"{stem}_{metric}"


def pairwise(X_a: np.ndarray, X_b: np.ndarray | None = None, metric: Metric = "dtw") -> np.ndarray:
    """Distances from every series in ``X_a`` to every series in ``X_b`` (or to itself)."""
    a = np.ascontiguousarray(X_a, dtype=float)
    b = None if X_b is None else np.ascontiguousarray(X_b, dtype=float)
    if metric == "euclidean":
        return euclidean_pairwise_distance(a, b)
    if metric == "dtw":
        return np.sqrt(dtw_pairwise_distance(a, b))
    if metric == "ddtw":  # DTW of the first derivatives: matches shape rather than level
        return np.sqrt(ddtw_pairwise_distance(a, b))
    if metric == "sbd":  # shape-based distance: 1 - maximum normalised cross-correlation
        return sbd_pairwise_distance(a, b)
    if metric == "msm":
        return msm_pairwise_distance(a, b)
    if metric == "erp":
        return erp_pairwise_distance(a, b)
    raise ValueError(f"unknown metric {metric!r}")


def rocket_features(X: np.ndarray, n_kernels: int = 10_000, random_state: int = 0) -> np.ndarray:
    """Standardised MiniRocket features with unit-length rows, shape ``(n, n_features)``.

    The transform is unsupervised, so computing it on the whole dataset reads no labels. Rows are
    normalised so that Euclidean distance between them ranks like cosine distance.
    """
    transform = MiniRocket(n_kernels=n_kernels, random_state=random_state)
    features = transform.fit_transform(np.asarray(X, dtype=float)[:, None, :])
    features = np.asarray(features, dtype=float)
    spread = features.std(axis=0)
    features = (features - features.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.where(norm > 0, norm, 1.0)


def rocket_distance_matrix(
    X: np.ndarray, n_kernels: int = 10_000, random_state: int = 0
) -> np.ndarray:
    """Pairwise distances in the MiniRocket feature space."""
    return euclidean_distances(rocket_features(X, n_kernels, random_state))


@dataclass(frozen=True)
class Neighborhood:
    """Neighbours of every instance, nearest first, the instance itself excluded.

    Attributes
    ----------
    order : (n, n - 1) array of int
        ``order[i, r]`` is the index of the ``r``-th nearest neighbour of ``i``.
    distance : (n, n - 1) array of float
        Matching distances.
    """

    order: np.ndarray
    distance: np.ndarray

    @classmethod
    def from_matrix(cls, D: np.ndarray) -> Neighborhood:
        n = len(D)
        masked = D.astype(float, copy=True)
        np.fill_diagonal(masked, np.inf)
        order = np.argsort(masked, axis=1, kind="stable")[:, : n - 1]
        return cls(order, np.take_along_axis(masked, order, axis=1))

    def knn(self, k: int) -> np.ndarray:
        """Indices of the ``k`` nearest neighbours, shape ``(n, k)``."""
        return self.order[:, : min(k, self.order.shape[1])]


class DistanceCache:
    """Lazily computed distance matrices and neighbourhoods of one dataset."""

    def __init__(self, X: np.ndarray):
        self.X = np.ascontiguousarray(X, dtype=float)
        self._matrices: dict[str, np.ndarray] = {}
        self._neighborhoods: dict[str, Neighborhood] = {}

    def matrix(self, metric: Metric) -> np.ndarray:
        if metric not in self._matrices:
            self._matrices[metric] = (
                rocket_distance_matrix(self.X)
                if metric == "rocket"
                else pairwise(self.X, None, metric)
            )
        return self._matrices[metric]

    def neighborhood(self, metric: Metric) -> Neighborhood:
        if metric not in self._neighborhoods:
            self._neighborhoods[metric] = Neighborhood.from_matrix(self.matrix(metric))
        return self._neighborhoods[metric]

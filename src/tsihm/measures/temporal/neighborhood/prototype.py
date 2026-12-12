r"""Margin to class prototypes.

Instead of neighbours, each class is summarised by one prototype and the series is placed between
its own class's and the closest other class's:

.. math::
    Proto(x) = \frac{d(x, p_{y(x)})}{d(x, p_{y(x)}) + \min_{c \ne y(x)} d(x, p_c)} \in [0, 1],

0.5 meaning equidistant, above that closer to another class. It is a smooth, typicality-like score
that does not depend on ``k``.

``prototype="medoid"``
    the series of the class with the least total DTW distance to the rest of it. The own-class
    medoid of a series is that of the class *without* it, computed exactly from the distance matrix.
``prototype="dba"``
    the DTW barycentre (DBA) of the class. A barycentre is not a leave-one-out quantity, so the
    prototypes of each fold are built from the other folds and the held-out series are scored
    against them.

A class with one series has no prototype of its own and scores 0.5.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from aeon.clustering.averaging import elastic_barycenter_average
from sklearn.model_selection import StratifiedKFold

from ....distances import DistanceCache, Metric, pairwise, suffixed
from ...base import BaseTSMeasure

DBA_ITERATIONS = 10
NEUTRAL = 0.5


def _margin(own: np.ndarray, other: np.ndarray) -> np.ndarray:
    total = own + other
    return np.divide(own, total, out=np.full(len(own), NEUTRAL), where=total > 0)


def medoid_margin(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Prototype margin with DTW medoids, leave-one-out for the own class."""
    n = len(y)
    classes = np.unique(y)
    to_medoid = np.full((n, len(classes)), np.inf)
    own = np.full(n, np.nan)
    for column, c in enumerate(classes):
        members = np.flatnonzero(y == c)
        within = D[np.ix_(members, members)]
        totals = within.sum(axis=1)
        to_medoid[:, column] = D[:, members[totals.argmin()]]  # the full-class medoid
        if len(members) > 1:
            # cost[j, a]: total distance of member j to the class without member a
            cost = totals[:, None] - within
            np.fill_diagonal(cost, np.inf)
            leave_out = members[cost.argmin(axis=0)]
            own[members] = D[members, leave_out]
    column_of = np.searchsorted(classes, y)
    others = to_medoid.copy()
    others[np.arange(n), column_of] = np.inf
    margin = _margin(np.nan_to_num(own), others.min(axis=1))
    return np.where(np.isnan(own), NEUTRAL, margin)


class PrototypeMargin(BaseTSMeasure):
    """Dataset-level prototype margin."""

    axis = "raw"

    def __init__(
        self,
        prototype: Literal["medoid", "dba"] = "medoid",
        n_splits: int = 5,
        random_state: int = 0,
        metric: Metric = "dtw",
    ):
        if prototype not in ("medoid", "dba"):
            raise ValueError(f"prototype must be 'medoid' or 'dba', got {prototype!r}")
        self.prototype = prototype
        self.n_splits = n_splits
        self.random_state = random_state
        if prototype == "dba" and metric != "dtw":
            raise ValueError("the DBA barycentre is defined for DTW only")
        self.metric = metric
        self.name = suffixed("Proto_medoid", metric) if prototype == "medoid" else "Proto_DBA"

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        if self.prototype == "medoid":
            cache = cache if cache is not None else DistanceCache(X)
            return medoid_margin(cache.matrix(self.metric), y)

        classes = np.unique(y)
        scores = np.full(len(y), NEUTRAL)
        folds = StratifiedKFold(self.n_splits, shuffle=True, random_state=self.random_state)
        for train, test in folds.split(X, y):
            barycentres = np.stack(
                [
                    elastic_barycenter_average(
                        X[train[y[train] == c]][:, None, :],
                        distance="dtw",
                        max_iters=DBA_ITERATIONS,
                        random_state=self.random_state,
                    )[0]
                    for c in classes
                ]
            )
            distances = pairwise(X[test], barycentres, "dtw")
            column_of = np.searchsorted(classes, y[test])
            own = distances[np.arange(len(test)), column_of]
            distances[np.arange(len(test)), column_of] = np.inf
            scores[test] = _margin(own, distances.min(axis=1))
        return scores

r"""Shapelet / motif conflict (SMC).

A series is in morphological conflict when it contains subsequences that resemble
discriminative shapelets of its own class *and* of other classes. With :math:`d_{same}` and
:math:`d_{opp}` the distance from the series to its closest same-class and other-class shapelet,
the spec's :math:`d_{opp} / (d_{same} + d_{opp})` equals 1 for a clear-cut series, 0.5 under
conflict, and falls to 0 when the series looks like another class. Because every measure here
grows with hardness, the complement is scored instead:

.. math::
    SMC(x) = \frac{\min_{s \in \mathcal{S}_{same}} d(x, s)}
                  {\min_{s \in \mathcal{S}_{same}} d(x, s) + \min_{s \in \mathcal{S}_{opp}} d(x, s) + \epsilon}

near 0 for typical series, near 0.5 under conflict and near 1 when the other class's shapelets fit
better than the own class's. ``d`` is the Euclidean distance between z-normalised subsequences.

The shapelet bank is built by random search, keeping per class the candidates whose distance
best separates that class from the rest (AUC). That selection reads labels, so it is cross-fitted:
each series is scored with a bank discovered on the other folds, never on data that includes it.
Otherwise the shapelets kept for its class would be, in part, the ones that happen to be close to it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from ....distances import DistanceCache
from ...base import BaseTSMeasure

FLAT_WINDOW_STD = 1e-8


def znormalize(subsequence: np.ndarray) -> np.ndarray:
    std = subsequence.std()
    return (subsequence - subsequence.mean()) / (std if std > FLAT_WINDOW_STD else 1.0)


def subsequence_distance(X: np.ndarray, shapelet: np.ndarray) -> np.ndarray:
    """Distance from each series of ``X`` to its best-matching subsequence, shape ``(n,)``.

    Both are z-normalised, so the squared per-point distance is ``2 (1 - corr)``; flat windows
    normalise to zero and sit at squared distance 1.
    """
    length = len(shapelet)
    windows = sliding_window_view(np.atleast_2d(X), length, axis=-1)  # (n, W, L), a view
    std = windows.std(axis=-1)
    dot = np.einsum(
        "nwl,l->nw", windows, shapelet
    )  # shapelet has zero mean, so the window mean drops out
    flat = std <= FLAT_WINDOW_STD
    squared = np.where(flat, 1.0, 2.0 - 2.0 * dot / (np.where(flat, 1.0, std) * length))
    return np.sqrt(np.clip(squared, 0.0, None).min(axis=-1))


@dataclass(frozen=True)
class ShapeletBank:
    """Shapelets with the class each one stands for and the series it was cut from."""

    shapelets: list[np.ndarray]
    labels: np.ndarray
    sources: np.ndarray

    def distances(self, X: np.ndarray) -> np.ndarray:
        """Distance from each series to each shapelet, shape ``(n, n_shapelets)``."""
        return np.column_stack([subsequence_distance(X, s) for s in self.shapelets])


def _auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Probability that a random positive has a higher score than a random negative."""
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def discover_shapelets(
    X: np.ndarray,
    y: np.ndarray,
    candidates_per_class: int = 40,
    keep_per_class: int = 5,
    length_fractions: Sequence[float] = (0.1, 0.2, 0.3),
    random_state: int | None = 0,
) -> ShapeletBank:
    """Random-search shapelets, keeping per class those whose proximity best identifies it."""
    rng = np.random.default_rng(random_state)
    n, length = X.shape
    lengths = sorted({min(length, max(4, int(f * length))) for f in length_fractions})

    shapelets, labels, sources = [], [], []
    for c in np.unique(y):
        members = np.flatnonzero(y == c)
        found = []
        for _ in range(candidates_per_class):
            source = int(rng.choice(members))
            size = int(rng.choice(lengths))
            start = int(rng.integers(0, length - size + 1))
            shapelet = znormalize(X[source, start : start + size])
            outside_source = np.arange(n) != source
            quality = _auc(
                -subsequence_distance(X[outside_source], shapelet), (y == c)[outside_source]
            )
            found.append((quality, shapelet, source))
        found.sort(key=lambda item: item[0], reverse=True)
        for _, shapelet, source in found[:keep_per_class]:
            shapelets.append(shapelet)
            labels.append(c)
            sources.append(source)
    return ShapeletBank(shapelets, np.array(labels), np.array(sources))


def _conflict(d_same: np.ndarray, d_opp: np.ndarray, epsilon: float) -> np.ndarray:
    """``d_same / (d_same + d_opp + epsilon)``, resolving the cases where a side has no shapelet."""
    with np.errstate(invalid="ignore"):
        ratio = d_same / (d_same + d_opp + epsilon)
    ratio = np.where(np.isinf(d_same) & np.isinf(d_opp), 0.5, ratio)
    ratio = np.where(np.isinf(d_same) & ~np.isinf(d_opp), 1.0, ratio)
    return np.where(np.isinf(d_opp) & ~np.isinf(d_same), 0.0, ratio)


def shapelet_conflict_score(
    x: np.ndarray,
    shapelets_same_class: Sequence[np.ndarray],
    shapelets_opp_class: Sequence[np.ndarray],
    epsilon: float = 1e-8,
) -> float:
    """Conflict of one series between the shapelets of its class and those of the others."""

    def closest(shapelets: Sequence[np.ndarray]) -> float:
        return min((subsequence_distance(x, znormalize(s))[0] for s in shapelets), default=np.inf)

    return float(
        _conflict(
            np.array([closest(shapelets_same_class)]),
            np.array([closest(shapelets_opp_class)]),
            epsilon,
        )[0]
    )


class ShapeletConflict(BaseTSMeasure):
    """Dataset-level SMC, cross-fitted."""

    name = "SMC"
    axis = "transformed"
    version = 2  # 1 selected shapelets with the labels of the series it then scored

    def __init__(
        self,
        candidates_per_class: int = 40,
        keep_per_class: int = 5,
        epsilon: float = 1e-8,
        n_splits: int = 5,
        random_state: int | None = 0,
    ):
        self.candidates_per_class = candidates_per_class
        self.keep_per_class = keep_per_class
        self.epsilon = epsilon
        self.n_splits = n_splits
        self.random_state = random_state

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        scores = np.empty(len(y))
        folds = StratifiedKFold(self.n_splits, shuffle=True, random_state=self.random_state)
        for train, test in folds.split(X, y):
            bank = discover_shapelets(
                X[train],
                y[train],
                self.candidates_per_class,
                self.keep_per_class,
                random_state=self.random_state,
            )
            distances = bank.distances(X[test])
            same_class = bank.labels[None, :] == y[test][:, None]
            d_same = np.where(same_class, distances, np.inf).min(axis=1)
            d_opp = np.where(~same_class, distances, np.inf).min(axis=1)
            scores[test] = _conflict(d_same, d_opp, self.epsilon)
        return scores

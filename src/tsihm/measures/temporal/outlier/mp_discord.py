r"""Discords against the own class (:math:`IH_{MP\_discord}`).

The matrix profile of a series *against the other series of its class* gives, for every subsequence
of length ``m``, the distance to its nearest subsequence in any classmate. A high value is a
discord: a stretch that no other series of the class resembles.

.. math::
    IH_{MP\_discord}(x) = \max_t \; MP\big(x, \mathcal{D}_{same\,class}, m\big)[t]

The distance is the z-normalised Euclidean distance of the matrix profile. It is computed as an AB
join of ``x`` against each classmate (never against itself), vectorised with matrix products instead
of one ``stumpy`` call per pair. ``reduce="mean"`` averages the profile instead of taking its peak.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ....distances import DistanceCache
from ...base import BaseTSMeasure
from .matrix_profile import default_subsequence_len

FLAT_STD = 1e-8
CHUNK_ELEMENTS = 4_000_000


def znormalized_windows(X: np.ndarray, m: int) -> np.ndarray:
    """All length-``m`` windows of each series, z-normalised (flat ones become zero)."""
    windows = sliding_window_view(X, m, axis=1)
    std = windows.std(axis=-1, keepdims=True)
    return (windows - windows.mean(axis=-1, keepdims=True)) / np.where(std > FLAT_STD, std, 1.0)


def ab_profile(a: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Distance of each window of ``a`` (``(W, m)``) to its nearest window in ``others`` (``(K, W, m)``)."""
    norm_a = (a**2).sum(axis=1)
    best = np.full(len(a), np.inf)
    per_chunk = max(1, CHUNK_ELEMENTS // max(1, len(a) * others.shape[1]))
    for start in range(0, len(others), per_chunk):
        b = others[start : start + per_chunk].reshape(-1, a.shape[1])
        squared = norm_a[:, None] + (b**2).sum(axis=1)[None, :] - 2.0 * a @ b.T
        best = np.minimum(best, squared.min(axis=1))
    return np.sqrt(np.clip(best, 0.0, None))


class MatrixProfileDiscord(BaseTSMeasure):
    """Dataset-level :math:`IH_{MP\\_discord}`, leave-one-out."""

    name = "MP_discord"
    axis = "transformed"

    def __init__(self, subsequence_len: int | None = None, reduce: Literal["max", "mean"] = "max"):
        if reduce not in ("max", "mean"):
            raise ValueError(f"reduce must be 'max' or 'mean', got {reduce!r}")
        self.subsequence_len = subsequence_len
        self.reduce = reduce

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        m = self.subsequence_len or default_subsequence_len(X.shape[1])
        windows = znormalized_windows(X, m)
        scores = np.zeros(len(y))
        for i in range(len(y)):
            classmates = np.flatnonzero((y == y[i]) & (np.arange(len(y)) != i))
            if len(classmates) == 0:
                continue
            profile = ab_profile(windows[i], windows[classmates])
            scores[i] = profile.max() if self.reduce == "max" else profile.mean()
        return scores

r"""Temporal hardness profile :math:`h_x(t)`.

kDN computed on sliding windows: at each position, the window of the series is compared (DTW)
with the windows at the same position of the other series, and :math:`h_x(t)` is the share of
its ``k`` nearest windows that belong to another class. The profile says *where* in time a
series is confused with other classes, not only how much.

.. math::
    h_x(t) = \frac{1}{k} \sum_{x_j \in kNN_{DTW}(W_{t,w}(x))} \mathbb{I}\big(y(x_j) \neq y(x)\big)

Each window contributes to the time points it covers, and a point's value is the mean over the
windows covering it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np

from ....distances import DistanceCache, Metric, pairwise, suffixed
from ...base import BaseTSMeasure

Summary = Literal["mean", "peak", "sparsity"]
SPARSITY_THRESHOLD = 0.5
SUMMARY_KEYS: dict[str, str] = {
    "mean": "accumulated_hardness",
    "peak": "peak_hardness",
    "sparsity": "sparsity_ratio",
}


def window_starts(length: int, window_size: int, stride: int) -> np.ndarray:
    """Start of every window; the last one is aligned to the end so no point is left uncovered."""
    if not 1 <= window_size <= length:
        raise ValueError(f"window_size must be in [1, {length}], got {window_size}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    starts = list(range(0, length - window_size + 1, stride))
    if starts[-1] != length - window_size:
        starts.append(length - window_size)
    return np.array(starts)


def _disagreement(distances: np.ndarray, labels: np.ndarray, own: np.ndarray, k: int) -> np.ndarray:
    """Share of the ``k`` nearest columns of each row whose label differs from ``own``."""
    k = min(k, int(np.isfinite(distances).sum(axis=1).min()))
    nearest = np.argpartition(distances, k - 1, axis=1)[:, :k]
    return (labels[nearest] != own[:, None]).mean(axis=1)


def _kdn_scores(D: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """kDN from a window-distance matrix whose diagonal is ignored."""
    masked = np.where(np.eye(len(D), dtype=bool), np.inf, D)
    return _disagreement(masked, y, y, k)


def windowed_profile(
    X: np.ndarray,
    y: np.ndarray,
    window_size: int,
    stride: int,
    local_score: Callable[[np.ndarray, np.ndarray], np.ndarray],
    distance: Metric = "dtw",
) -> np.ndarray:
    """A per-series, per-time-point profile of a local hardness measure, shape ``(n, T)``.

    ``local_score(D, y)`` turns the ``distance`` (DTW by default) between the windows at one position
    into one score per series; each window then contributes to the time points it covers.
    """
    X = np.asarray(X, dtype=float)
    starts = window_starts(X.shape[1], window_size, stride)
    per_window = np.empty((len(X), len(starts)))
    for column, start in enumerate(starts):
        D = pairwise(X[:, start : start + window_size], None, distance)
        per_window[:, column] = local_score(D, y)
    return _spread_over_time(per_window, starts, window_size, X.shape[1])


def _spread_over_time(
    per_window: np.ndarray, starts: np.ndarray, window_size: int, length: int
) -> np.ndarray:
    """Average window values over the time points each window covers; ``per_window`` is ``(..., W)``."""
    total = np.zeros(per_window.shape[:-1] + (length,))
    covered = np.zeros(length)
    for column, start in enumerate(starts):
        total[..., start : start + window_size] += per_window[..., column : column + 1]
        covered[start : start + window_size] += 1
    return total / covered


def _summaries(profile: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "peak_hardness": profile.max(axis=-1),
        "accumulated_hardness": profile.mean(axis=-1),
        "sparsity_ratio": (profile > SPARSITY_THRESHOLD).mean(axis=-1),
    }


def temporal_kdn_profile(
    x: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    window_size: int,
    stride: int = 1,
    k: int = 5,
    *,
    label: int,
) -> dict[str, np.ndarray | float]:
    """Hardness profile of one series against a training set.

    ``label`` is the class of ``x``; the profile is undefined without it.

    Returns
    -------
    dict
        ``profile`` (length ``T``), ``peak_hardness`` (its maximum), ``accumulated_hardness``
        (its mean) and ``sparsity_ratio`` (share of time points with ``h_x(t) > 0.5``).
    """
    x = np.asarray(x, dtype=float)
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    starts = window_starts(len(x), window_size, stride)
    own = np.array([label])

    per_window = np.empty((1, len(starts)))
    for column, start in enumerate(starts):
        window = slice(start, start + window_size)
        distances = pairwise(x[None, window], X_train[:, window], "dtw")
        per_window[:, column] = _disagreement(distances, y_train, own, k)

    profile = _spread_over_time(per_window, starts, window_size, len(x))
    summary = _summaries(profile)
    return {"profile": profile[0], **{name: float(value[0]) for name, value in summary.items()}}


class TemporalKDN(BaseTSMeasure):
    """Dataset-level :math:`h_x(t)`, leave-one-out, reduced to one score per series.

    Parameters
    ----------
    window_size : int, optional
        Defaults to a fifth of the series length (at least 8 points).
    stride : int, optional
        Defaults to half the window.
    k : int
        Neighbours per window.
    summary : {"mean", "peak", "sparsity"}
        How the profile becomes a score: its mean (accumulated hardness), its maximum, or the
        share of time points above 0.5.
    """

    name = "TKDN"
    axis = "raw"

    def __init__(
        self,
        window_size: int | None = None,
        stride: int | None = None,
        k: int = 5,
        summary: Summary = "mean",
        distance: Metric = "dtw",
    ):
        if summary not in SUMMARY_KEYS:
            raise ValueError(f"summary must be one of {tuple(SUMMARY_KEYS)}, got {summary!r}")
        self.window_size = window_size
        self.stride = stride
        self.k = k
        self.summary = summary
        self.distance = distance
        self.name = suffixed("TKDN", distance)

    def _window_and_stride(self, length: int) -> tuple[int, int]:
        window = self.window_size or min(length, max(8, length // 5))
        return window, self.stride or max(1, window // 2)

    def profile(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Profiles of every series, shape ``(n, T)``."""
        window_size, stride = self._window_and_stride(X.shape[1])
        return windowed_profile(
            X,
            y,
            window_size,
            stride,
            lambda D, labels: _kdn_scores(D, labels, self.k),
            self.distance,
        )

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        return _summaries(self.profile(X, y))[SUMMARY_KEYS[self.summary]]

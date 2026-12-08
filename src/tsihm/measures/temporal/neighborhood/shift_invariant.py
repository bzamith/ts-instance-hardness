r"""Shift-invariant temporal profiles (SI_TKDN, SI_TN2).

TKDN compares the window of a series with the windows *at the same position* of the others, so a
pattern that has moved a few points looks like a different one. Here each window is compared with
the windows of every other series at *any* position (z-normalised Euclidean distance, as in the
matrix profile), and two local scores are read:

``SI_TKDN``
    share of the ``k`` nearest windows, anywhere, that belong to another class;
``SI_TN2``
    the N2 margin of the window, :math:`1 - 1/(r + 1)` with :math:`r` the distance to the nearest
    window of the own class over the distance to the nearest window of another class.

Both are profiles :math:`h_x(t)` as in TKDN, and their mean is the score. Query windows step by half
a window and candidates by a quarter, which keeps the cost at a few matrix products per series.
Windows of the series itself are never candidates.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ....distances import DistanceCache
from ...base import BaseTSMeasure
from .temporal_kdn import _spread_over_time, window_starts

FLAT_STD = 1e-8
CHUNK_ELEMENTS = 6_000_000
EPSILON = 1e-12


def _znormalized(windows: np.ndarray) -> np.ndarray:
    std = windows.std(axis=-1, keepdims=True)
    return (
        (windows - windows.mean(axis=-1, keepdims=True)) / np.where(std > FLAT_STD, std, 1.0)
    ).astype(np.float32)


def neighbour_windows(
    X: np.ndarray,
    y: np.ndarray,
    window: int,
    k: int = 5,
    query_stride: int | None = None,
    candidate_stride: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local scores of every query window of every series, and where the windows start.

    Returns ``(disagreement, margin, starts)``, the first two of shape ``(n, n_windows)``.
    """
    n, length = X.shape
    query_stride = query_stride or max(1, window // 2)
    candidate_stride = candidate_stride or max(1, window // 4)
    starts = window_starts(length, window, query_stride)
    all_windows = sliding_window_view(np.asarray(X, dtype=float), window, axis=1)
    queries = _znormalized(all_windows[:, starts])  # (n, Wq, m)
    candidates = _znormalized(all_windows[:, np.arange(0, length - window + 1, candidate_stride)])
    per_series = candidates.shape[1]
    flat = candidates.reshape(-1, window)
    flat_norm = (flat**2).sum(axis=1)
    flat_label = np.repeat(y, per_series)

    disagreement = np.empty((n, len(starts)))
    margin = np.empty((n, len(starts)))
    rows_per_chunk = max(per_series, CHUNK_ELEMENTS // len(starts))
    for i in range(n):
        q = queries[i]
        q_norm = (q**2).sum(axis=1)
        top_d = np.full((len(starts), k), np.inf, dtype=np.float32)
        top_l = np.full((len(starts), k), -1, dtype=y.dtype)
        best_same = np.full(len(starts), np.inf, dtype=np.float32)
        best_other = np.full(len(starts), np.inf, dtype=np.float32)

        own = slice(i * per_series, (i + 1) * per_series)
        for lo, hi in ((0, own.start), (own.stop, len(flat))):
            for start in range(lo, hi, rows_per_chunk):
                stop = min(start + rows_per_chunk, hi)
                d2 = q_norm[:, None] + flat_norm[None, start:stop] - 2.0 * q @ flat[start:stop].T
                labels = flat_label[start:stop]
                same = labels == y[i]
                best_same = np.minimum(best_same, np.where(same, d2, np.inf).min(axis=1))
                best_other = np.minimum(best_other, np.where(~same, d2, np.inf).min(axis=1))

                kk = min(k, d2.shape[1])
                nearest = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
                pooled_d = np.concatenate([top_d, np.take_along_axis(d2, nearest, axis=1)], axis=1)
                pooled_l = np.concatenate([top_l, labels[nearest]], axis=1)
                keep = np.argpartition(pooled_d, k - 1, axis=1)[:, :k]
                top_d = np.take_along_axis(pooled_d, keep, axis=1)
                top_l = np.take_along_axis(pooled_l, keep, axis=1)

        disagreement[i] = (top_l != y[i]).mean(axis=1)
        ratio = np.sqrt(np.clip(best_same, 0, None)) / (
            np.sqrt(np.clip(best_other, 0, None)) + EPSILON
        )
        margin[i] = 1.0 - 1.0 / (ratio + 1.0)
    return disagreement, margin, starts


class _ShiftInvariant(BaseTSMeasure):
    axis = "raw"
    local: str  # "disagreement" or "margin"

    def __init__(self, window_fraction: float = 0.2, k: int = 5):
        self.window_fraction = window_fraction
        self.k = k

    def profile(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The profile, shape ``(n, T)``."""
        length = X.shape[1]
        window = min(length, max(8, round(self.window_fraction * length)))
        disagreement, margin, starts = neighbour_windows(X, y, window, self.k)
        per_window = disagreement if self.local == "disagreement" else margin
        return _spread_over_time(per_window, starts, window, length)

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        return self.profile(X, y).mean(axis=1)


class ShiftInvariantTemporalKDN(_ShiftInvariant):
    name = "SI_TKDN"
    local = "disagreement"


class ShiftInvariantTemporalN2(_ShiftInvariant):
    name = "SI_TN2"
    local = "margin"

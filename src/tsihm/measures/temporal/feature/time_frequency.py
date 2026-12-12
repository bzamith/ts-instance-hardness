r"""Time-frequency overlap (TFO).

The series becomes a magnitude spectrogram (STFT) and is compared, by cosine similarity, with
the mean spectrogram of a reference class:

.. math::
    TFO(x) = 1 - \cos\big(S_x(t, f), \bar{S}_{target}(t, f)\big)

``against`` picks the reference. With ``"own"`` (default) it is the instance's own class
(leave-one-out) and TFO is its spectral atypicality. With ``"other"`` it is the mean spectrogram
of all the other classes and the score is the cosine similarity itself, the spectral overlap with
the opposing classes: the higher, the more the series sounds like someone else.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.signal import stft

from ....distances import DistanceCache
from ...base import BaseTSMeasure

Reference = Literal["own", "other"]


def spectrogram(X: np.ndarray, fs: float = 1.0, nperseg: int | None = None) -> np.ndarray:
    """Magnitude STFT of each series, flattened to ``(n, n_freq * n_frames)``."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    nperseg = nperseg or max(8, X.shape[1] // 4)
    _, _, Z = stft(X, fs=fs, nperseg=min(nperseg, X.shape[1]), axis=-1)
    return np.abs(Z).reshape(len(X), -1)


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity; a zero vector is similar to nothing."""
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide((a * b).sum(axis=-1), norm, out=np.zeros(len(a)), where=norm > 0)


def time_frequency_overlap(x: np.ndarray, X_target_class: np.ndarray, fs: float = 1.0) -> float:
    """``1 - cosine`` between the spectrogram of ``x`` and the mean spectrogram of the class."""
    mean_target = spectrogram(X_target_class, fs).mean(axis=0, keepdims=True)
    return float(1.0 - _cosine(spectrogram(x, fs), mean_target)[0])


class TimeFrequencyOverlap(BaseTSMeasure):
    """Dataset-level TFO."""

    name = "TFO"
    axis = "transformed"

    def __init__(self, fs: float = 1.0, against: Reference = "own", nperseg: int | None = None):
        if against not in ("own", "other"):
            raise ValueError(f"against must be 'own' or 'other', got {against!r}")
        self.fs = fs
        self.against = against
        self.nperseg = nperseg

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        S = spectrogram(X, self.fs, self.nperseg)
        n_classes = int(y.max()) + 1
        class_sum = np.stack([S[y == c].sum(axis=0) for c in range(n_classes)])
        class_size = np.bincount(y, minlength=n_classes)[:, None]

        own_sum, own_size = class_sum[y] - S, class_size[y] - 1  # leave the instance out
        if self.against == "own":
            reference = np.divide(own_sum, own_size, out=np.zeros_like(S), where=own_size > 0)
            return 1.0 - _cosine(S, reference)

        other_sum = class_sum.sum(axis=0) - class_sum[y]
        other_size = len(y) - class_size[y]
        return _cosine(S, other_sum / np.maximum(other_size, 1))

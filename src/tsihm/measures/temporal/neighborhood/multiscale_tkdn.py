r"""Multi-scale temporal kDN (mTKDN).

The temporal profile :math:`h_x(t, w)` depends on the window ``w``: too short and it reads noise,
too long and it dilutes a local conflict. mTKDN computes the profile at several scales (fractions
of the series length) and averages, over scales, a blend of the profile's peak and its mean:

.. math::
    mTKDN(x) = \frac{1}{|W|} \sum_{w \in W}
        \Big[ \alpha \max_t h_x(t, w) + (1 - \alpha) \bar{h}_x(w) \Big]

Fractions that map to the same window on a short series are used once.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ....distances import DistanceCache, Metric
from ...base import BaseTSMeasure
from .temporal_kdn import TemporalKDN

MIN_WINDOW = 4


def window_sizes(length: int, fractions: Sequence[float]) -> list[int]:
    """Distinct window sizes for the given fractions of the series length."""
    return sorted({min(length, max(MIN_WINDOW, round(f * length))) for f in fractions})


class MultiScaleProfile(BaseTSMeasure):
    """A windowed hardness profile computed at several scales and blended into one score.

    Subclasses give the profile of one window size in :meth:`profile_at`.
    """

    def __init__(self, fractions: Sequence[float] = (0.05, 0.10, 0.20, 0.40), alpha: float = 0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.fractions = tuple(fractions)
        self.alpha = alpha

    def profile_at(self, X: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
        raise NotImplementedError

    def blend(self, profiles: Sequence[np.ndarray]) -> np.ndarray:
        """Blend of peak and mean of each scale's profile, averaged over scales."""
        return np.mean(
            [
                self.alpha * profile.max(axis=1) + (1 - self.alpha) * profile.mean(axis=1)
                for profile in profiles
            ],
            axis=0,
        )

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        return self.blend(
            [self.profile_at(X, y, window) for window in window_sizes(X.shape[1], self.fractions)]
        )


class MultiScaleTemporalKDN(MultiScaleProfile):
    """Dataset-level mTKDN, leave-one-out."""

    axis = "raw"

    def __init__(
        self,
        fractions: Sequence[float] = (0.05, 0.10, 0.20, 0.40),
        alpha: float = 0.5,
        k: int = 5,
        distance: Metric = "dtw",
    ):
        super().__init__(fractions, alpha)
        self.k = k
        self.distance = distance
        self.name = "mTKDN" if distance == "dtw" else f"mTKDN_{distance}"

    def profile_at(self, X: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
        return TemporalKDN(window_size=window, k=self.k, distance=self.distance).profile(X, y)

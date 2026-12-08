r"""Subsequence outliers through the matrix profile, :math:`LOF_{MP}`.

The matrix profile :math:`P_x` of a series (the distance from each subsequence of length ``m``
to its nearest other subsequence) is high where the series has a *discord*. The Local Outlier
Factor of :math:`P_x` among the profiles of the other series says how unusual that pattern of
discords is:

.. math::
    P_x = \text{MatrixProfile}(x, m), \qquad LOF_{MP}(x) = \text{LOF}(P_x, \{P_{x_i}\}_{i=1}^N)

Values near 1 are inliers; the larger, the more atypical. The score does not read the labels.
"""

from __future__ import annotations

import numpy as np
import stumpy
from sklearn.neighbors import LocalOutlierFactor

from ....distances import DistanceCache
from ...base import BaseTSMeasure


def matrix_profiles(X: np.ndarray, subsequence_len: int) -> np.ndarray:
    """Self-join matrix profile of each series, shape ``(n, T - m + 1)``."""
    profiles = np.array(
        [stumpy.stump(np.asarray(x, dtype=float), subsequence_len)[:, 0].astype(float) for x in X]
    )
    # Subsequences without a valid neighbour come back infinite; cap them at the largest finite value.
    finite = np.isfinite(profiles)
    return np.where(finite, profiles, profiles[finite].max() if finite.any() else 0.0)


def default_subsequence_len(length: int) -> int:
    return max(4, length // 10)


def matrix_profile_outlier_factor(
    x: np.ndarray, X_train: np.ndarray, subsequence_len: int
) -> float:
    """LOF of the matrix profile of ``x`` with respect to those of ``X_train``."""
    reference = matrix_profiles(X_train, subsequence_len)
    model = LocalOutlierFactor(n_neighbors=min(20, len(reference) - 1), novelty=True).fit(reference)
    return float(-model.score_samples(matrix_profiles(x[None], subsequence_len))[0])


class MatrixProfileOutlier(BaseTSMeasure):
    """Dataset-level :math:`LOF_{MP}`, leave-one-out."""

    name = "LOF_MP"
    axis = "transformed"

    def __init__(self, subsequence_len: int | None = None, n_neighbors: int = 20):
        self.subsequence_len = subsequence_len
        self.n_neighbors = n_neighbors

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        window = self.subsequence_len or default_subsequence_len(X.shape[1])
        profiles = matrix_profiles(X, window)
        lof = LocalOutlierFactor(n_neighbors=min(self.n_neighbors, len(X) - 1))
        lof.fit(profiles)
        return -lof.negative_outlier_factor_

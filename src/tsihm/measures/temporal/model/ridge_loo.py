r"""Closed-form leave-one-out ridge on MiniRocket features (a cheap stand-in for the pool).

A ridge regression of the one-hot labels on the MiniRocket features is a linear-in-the-labels
learner, and its leave-one-out predictions need no refitting. With the hat matrix
:math:`H = K (K + \lambda I)^{-1}`, :math:`K = F F^\top`, the prediction for series :math:`i` from a
model trained without it is

.. math::
    \hat{y}^{(-i)}_i = \frac{\hat{y}_i - H_{ii}\, y_i}{1 - H_{ii}},

and the hardness is the margin by which a wrong class outscores the true one,
:math:`\max_{c \ne y(x)} \hat{y}^{(-i)}_{ic} - \hat{y}^{(-i)}_{i,y(x)}`. The intercept is a constant
column that the penalty hardly touches. The penalty is ``lam_scale`` times the mean of ``diag(K)``,
fixed beforehand rather than tuned on the data being scored.

This is a ROCKET classifier in miniature, and a ROCKET classifier is a member of the pool: expect a
high correlation with the reference that says little about the measure being independent of it.
"""

from __future__ import annotations

import numpy as np

from ....distances import DistanceCache, rocket_features
from ...base import BaseTSMeasure

INTERCEPT_WEIGHT = 1e3  # relative to the mean of diag(K): the intercept is effectively unpenalised


def loo_ridge_scores(F: np.ndarray, y: np.ndarray, lam_scale: float = 1.0) -> np.ndarray:
    """Leave-one-out scores of a one-hot ridge on features ``F``, shape ``(n, n_classes)``."""
    n = len(y)
    targets = np.eye(int(y.max()) + 1)[y]
    K = F @ F.T
    scale = K.diagonal().mean()
    K = K + INTERCEPT_WEIGHT * scale
    penalty = lam_scale * scale
    H = K @ np.linalg.inv(K + penalty * np.eye(n))
    fitted = H @ targets
    leverage = H.diagonal()[:, None]
    return (fitted - leverage * targets) / (1.0 - leverage)


class RidgeLeaveOneOut(BaseTSMeasure):
    """Hardness from exact leave-one-out ridge predictions on MiniRocket features."""

    name = "RidgeLOO"
    axis = "transformed"

    def __init__(self, n_kernels: int = 10_000, lam_scale: float = 1.0, random_state: int = 0):
        self.n_kernels = n_kernels
        self.lam_scale = lam_scale
        self.random_state = random_state

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        scores = loo_ridge_scores(
            rocket_features(X, self.n_kernels, self.random_state), y, self.lam_scale
        )
        own = scores[np.arange(len(y)), y]
        rivals = scores.copy()
        rivals[np.arange(len(y)), y] = -np.inf
        return rivals.max(axis=1) - own

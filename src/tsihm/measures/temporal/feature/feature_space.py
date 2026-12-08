r"""Hardness in a space of global descriptors, :math:`IH_{feat}`.

Each series becomes its 22 catch22 features (Lubba et al., 2019), standardised, and a classical
tabular measure (kDN by default) is computed there:

.. math::
    \mathbf{f}_x = \phi(x) \in \mathbb{R}^{22}, \qquad
    IH_{feat}(x) = kDN(\mathbf{f}_x, \mathbf{F}_{train}, y_{train})

It separates series that are hard because of their shape from those that are hard because their
summary statistics overlap with another class.
"""

from __future__ import annotations

import numpy as np
from aeon.transformations.collection.feature_based import Catch22
from sklearn.preprocessing import StandardScaler

from ....distances import DistanceCache
from ...base import BaseTSMeasure
from ...classic import ClassicHardness


def catch22_features(X: np.ndarray) -> np.ndarray:
    """Standardised catch22 descriptors, shape ``(n, 22)``; undefined values become the mean."""
    features = Catch22(replace_nans=True).fit_transform(np.asarray(X, dtype=float)[:, None, :])
    return StandardScaler().fit_transform(np.asarray(features, dtype=float))


def feature_space_ih(X_train: np.ndarray, y_train: np.ndarray, measure: str = "kDN") -> np.ndarray:
    """Classical measure ``measure`` computed on the catch22 descriptors of ``X_train``."""
    features = catch22_features(X_train)
    return ClassicHardness(features, np.asarray(y_train), distance="euclidean").measure(measure)


class FeatureSpaceHardness(BaseTSMeasure):
    """:math:`IH_{feat}` for a chosen classical measure."""

    name = "IH_feat"
    axis = "raw"

    def __init__(self, measure: str = "kDN"):
        self.measure = measure

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        return feature_space_ih(X, y, self.measure)

    def __repr__(self) -> str:
        return f"FeatureSpaceHardness(measure={self.measure!r})"

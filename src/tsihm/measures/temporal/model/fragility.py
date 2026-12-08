r"""Fragility under linear simplification (:math:`ORS_{Fragility}`).

How coarse a piecewise-linear summary of the series (Ramer-Douglas-Peucker) can get before a
classifier changes its mind:

.. math::
    ORS_{Fragility}(x) = \min \{ \epsilon \mid M(\text{RDP}(x, \epsilon)) \neq M(x) \}

``epsilon`` is the largest vertical deviation the simplification may introduce, in units of the
series' standard deviation. :func:`linear_simplification_fragility` returns that threshold (small
means fragile; ``inf`` if no ``epsilon`` of the grid flips the prediction). The dataset-level
measure maps it to a hardness in ``[0, 1]``: ``1 - epsilon / epsilon_max``, so that the most
fragile series score highest and robust ones score 0.

The dataset-level measure is model-dependent: the classifier ``M`` is fitted on the training folds
of a stratified cross-validation and each series is judged by the model that never saw it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from aeon.classification.convolution_based import RocketClassifier
from sklearn.model_selection import StratifiedKFold

from ....distances import DistanceCache
from ...base import BaseTSMeasure

DEFAULT_EPSILONS = np.linspace(0.01, 0.5, 20)

PredictFn = Callable[[np.ndarray], np.ndarray]


def rdp_indices(x: np.ndarray, tolerance: float) -> np.ndarray:
    """Points kept by Ramer-Douglas-Peucker, with a vertical-deviation tolerance."""
    keep = np.zeros(len(x), dtype=bool)
    keep[[0, -1]] = True
    pending = [(0, len(x) - 1)]
    while pending:
        low, high = pending.pop()
        if high - low < 2:
            continue
        inner = np.arange(low + 1, high)
        chord = x[low] + (x[high] - x[low]) * (inner - low) / (high - low)
        deviation = np.abs(x[low + 1 : high] - chord)
        worst = int(deviation.argmax())
        if deviation[worst] > tolerance:
            split = low + 1 + worst
            keep[split] = True
            pending += [(low, split), (split, high)]
    return np.flatnonzero(keep)


def simplify(x: np.ndarray, tolerance: float) -> np.ndarray:
    """``x`` replaced by the linear interpolation of its RDP skeleton, at full length."""
    kept = rdp_indices(x, tolerance)
    return np.interp(np.arange(len(x)), kept, x[kept])


def simplification_ladder(x: np.ndarray, epsilons: np.ndarray) -> np.ndarray:
    """``x`` followed by its simplifications at each epsilon, shape ``(1 + len(epsilons), T)``."""
    scale = x.std() or 1.0
    return np.vstack([x] + [simplify(x, e * scale) for e in epsilons])


def _first_flip(predictions: np.ndarray, epsilons: np.ndarray) -> np.ndarray:
    """Smallest epsilon at which each row's prediction departs from its first entry."""
    changed = predictions[:, 1:] != predictions[:, :1]
    first = changed.argmax(axis=1)
    return np.where(changed.any(axis=1), epsilons[first], np.inf)


def linear_simplification_fragility(
    x: np.ndarray, model_predict_fn: PredictFn, epsilons: np.ndarray = DEFAULT_EPSILONS
) -> float:
    """Smallest epsilon whose simplification changes the prediction; ``inf`` if none does.

    ``model_predict_fn`` maps an array ``(m, T)`` to ``m`` labels.
    """
    x = np.asarray(x, dtype=float)
    predictions = np.asarray(model_predict_fn(simplification_ladder(x, epsilons)))
    return float(_first_flip(predictions[None, :], epsilons)[0])


def _default_model() -> RocketClassifier:
    return RocketClassifier(n_kernels=500, random_state=0)


class LinearSimplificationFragility(BaseTSMeasure):
    """Dataset-level :math:`ORS_{Fragility}` as a hardness in ``[0, 1]``."""

    name = "ORS"
    axis = "transformed"

    def __init__(
        self,
        model_factory: Callable[[], object] = _default_model,
        epsilons: np.ndarray = DEFAULT_EPSILONS,
        n_splits: int = 5,
        random_state: int | None = 0,
    ):
        self.model_factory = model_factory
        self.epsilons = np.asarray(epsilons, dtype=float)
        self.n_splits = n_splits
        self.random_state = random_state

    def thresholds(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Out-of-fold fragility threshold of every series (``inf`` when robust)."""
        thresholds = np.empty(len(y))
        folds = StratifiedKFold(self.n_splits, shuffle=True, random_state=self.random_state)
        for train, test in folds.split(X, y):
            model = self.model_factory().fit(X[train], y[train])
            ladders = np.stack([simplification_ladder(X[i], self.epsilons) for i in test])
            flat = ladders.reshape(-1, X.shape[1])
            predictions = np.asarray(model.predict(flat)).reshape(len(test), -1)
            thresholds[test] = _first_flip(predictions, self.epsilons)
        return thresholds

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        epsilon_max = self.epsilons.max()
        thresholds = self.thresholds(X, y)
        return np.where(np.isinf(thresholds), 0.0, 1.0 - thresholds / epsilon_max)

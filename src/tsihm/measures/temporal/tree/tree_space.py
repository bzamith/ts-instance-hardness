r"""Tree measures (DS, DCP, TD_P, TD_U) on temporal representations.

The classical tree measures fit CART on the raw points of the series, where a split such as
:math:`x_t \ge c` rarely means anything without its temporal context. Here the same trees (unpruned
and cost-complexity pruned, in-sample, as in PyHard) are fitted on features that describe *shape*:

``shapelet``
    Distances from the series to class-discriminative shapelets, so a split reads "a subsequence
    like this one is present". Shapelets are the ones of :func:`discover_shapelets`; a shapelet's
    distance on the series it was cut from (zero by construction) is replaced by its median over
    the other series, so no series is isolated by its own subsequence.
``interval``
    Mean, standard deviation and slope of random intervals, the features of the Time Series
    Forest, here on one fixed set of intervals.
``catch22``
    The 22 canonical descriptors.
``minirocket``
    A small MiniRocket transform (504 features, to keep the pruning search affordable).

Their meaning follows the classical measures: TD is how many chained tests isolate the series, DS
how small its leaf is, DCP how impure. They are in-sample statistics of a fitted tree, so they are
a proxy for the structure of the boundary rather than for out-of-fold error.

No library ships a single shapelet tree (aeon provides ``ShapeletTransformClassifier`` and
``RDSTClassifier``, which are ensembles on top of a transform), so these are trees on the
transformed space.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ....distances import DistanceCache, rocket_features
from ...base import BaseTSMeasure
from ...classic import ClassicHardness
from ...classic.suite import TREE_BASED
from ..feature.feature_space import catch22_features
from ..model.shapelet_conflict import discover_shapelets

TREE_SPACES: tuple[str, ...] = ("shapelet", "interval", "catch22", "minirocket")
MINIROCKET_KERNELS = 504
MIN_INTERVAL = 3


def interval_features(X: np.ndarray, n_intervals: int, rng: np.random.Generator) -> np.ndarray:
    """Mean, std and slope of ``n_intervals`` random intervals, shape ``(n, 3 * n_intervals)``."""
    length = X.shape[1]
    columns = []
    for _ in range(n_intervals):
        size = int(rng.integers(MIN_INTERVAL, length + 1))
        start = int(rng.integers(0, length - size + 1))
        window = X[:, start : start + size]
        t = np.arange(size) - (size - 1) / 2
        slope = (window - window.mean(axis=1, keepdims=True)) @ t / (t @ t)
        columns += [window.mean(axis=1), window.std(axis=1), slope]
    return np.column_stack(columns)


def shapelet_features(X: np.ndarray, y: np.ndarray, random_state: int) -> np.ndarray:
    """Distances to shapelets, with each shapelet's own source series set to the median."""
    bank = discover_shapelets(
        X, y, candidates_per_class=50, keep_per_class=10, random_state=random_state
    )
    distances = bank.distances(X)
    for column, source in enumerate(bank.sources):
        distances[source, column] = np.median(np.delete(distances[:, column], source))
    return distances


def tree_space_features(X: np.ndarray, y: np.ndarray, space: str, random_state: int) -> np.ndarray:
    if space == "shapelet":
        return shapelet_features(X, y, random_state)
    if space == "interval":
        n_intervals = max(10, 3 * round(np.sqrt(X.shape[1])))
        return interval_features(X, n_intervals, np.random.default_rng(random_state))
    if space == "catch22":
        return catch22_features(X)
    if space == "minirocket":
        return rocket_features(X, MINIROCKET_KERNELS, random_state)
    raise ValueError(f"unknown space {space!r}; expected one of {TREE_SPACES}")


class TreeSpaceSuite:
    """Builds a space's features and fits its trees once, for the four measures that read them."""

    def __init__(self, space: str, random_state: int = 0):
        if space not in TREE_SPACES:
            raise ValueError(f"unknown space {space!r}; expected one of {TREE_SPACES}")
        self.space = space
        self.random_state = random_state
        self._inputs: tuple[np.ndarray, np.ndarray] | None = None
        self._hardness: ClassicHardness | None = None

    def hardness(self, X: np.ndarray, y: np.ndarray) -> ClassicHardness:
        if self._hardness is None or self._inputs[0] is not X or self._inputs[1] is not y:
            features = tree_space_features(X, y, self.space, self.random_state)
            self._hardness = ClassicHardness(
                features, y, "euclidean", random_state=self.random_state
            )
            self._inputs = (X, y)
        return self._hardness


class TreeSpaceMeasure(BaseTSMeasure):
    """One of DS, DCP, TD_P, TD_U computed on a temporal representation."""

    axis = "transformed"

    def __init__(self, code: str, suite: TreeSpaceSuite):
        if code not in TREE_BASED:
            raise ValueError(f"code must be one of {TREE_BASED}, got {code!r}")
        self.code = code
        self.suite = suite
        self.name = f"{code}_{suite.space}"

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        return self.suite.hardness(X, y).measure(self.code)


def tree_space_measures(
    spaces: Sequence[str] = TREE_SPACES, random_state: int = 0
) -> list[TreeSpaceMeasure]:
    """DS, DCP, TD_P and TD_U on each space: ``DS_shapelet``, ``TD_P_catch22``, ..."""
    suites = [TreeSpaceSuite(space, random_state) for space in spaces]
    return [TreeSpaceMeasure(code, suite) for suite in suites for code in TREE_BASED]

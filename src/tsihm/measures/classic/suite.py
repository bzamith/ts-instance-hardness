"""The 19 classical instance hardness measures, applied to time series.

Neighbourhood measures read a distance matrix (DTW by default, so they follow the temporal
axis). Tree, likelihood, class-balance and overlap measures are tabular by definition and use
the series as a flat vector. Every measure returns values in ``[0, 1]``, higher meaning harder.

References
----------
Smith, Martinez & Giraud-Carrier (2014). An instance level analysis of data complexity.
Arruda, Prudêncio & Lorena (2020). PyHard: a novel tool for generating hardness embeddings.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from ...distances import METRICS, DistanceCache, Metric
from ..base import BaseTSMeasure
from . import balance, likelihood, neighbors, overlap, trees

logger = logging.getLogger(__name__)

CLASSIC_MEASURES: tuple[str, ...] = (
    "kDN", "N1", "N2", "LSC", "LSR", "Harmfulness", "Usefulness",
    "DS", "DCP", "TD_P", "TD_U",
    "CL", "CLD",
    "MV", "CB",
    "F1", "F2", "F3", "F4",
)  # fmt: skip

#: Measures read off a decision tree fitted on the flat vector.
TREE_BASED: tuple[str, ...] = ("DS", "DCP", "TD_P", "TD_U")

#: Measures that read a distance matrix; the others see the series as a flat vector.
DISTANCE_BASED: tuple[str, ...] = ("kDN", "N1", "N2", "LSC", "LSR", "Harmfulness", "Usefulness")


class ClassicHardness:
    """Computes the classical measures of one dataset, sharing what they have in common.

    Parameters
    ----------
    X : (n, T) array
    y : (n,) array of int
    distance : {"euclidean", "dtw", "msm", "sbd", "ddtw"}
        Metric of the neighbourhood measures.
    cache : DistanceCache, optional
        Reuse distances already computed for ``X``.
    k : int
        Neighbourhood size of kDN.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        distance: Metric = "dtw",
        cache: DistanceCache | None = None,
        k: int = 5,
        n_jobs: int | None = None,
        random_state: int | None = None,
    ):
        if len(X) != len(y):
            raise ValueError(f"X and y differ in length: {len(X)} vs {len(y)}")
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y).ravel()
        self.distance = distance
        self.k = k
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.cache = cache if cache is not None else DistanceCache(self.X)
        self._memo: dict[str, object] = {}
        self._measures = self._build_dispatch()

    def _cached(self, key: str, build: Callable[[], object]):
        if key not in self._memo:
            self._memo[key] = build()
        return self._memo[key]

    def _matrix(self) -> np.ndarray:
        return self.cache.matrix(self.distance)

    def _full_tree(self):
        return self._cached(
            "full_tree", lambda: trees.unpruned_tree(self.X, self.y, self.random_state)
        )

    def _pruned_tree(self):
        return self._cached(
            "pruned_tree", lambda: trees.pruned_tree(self.X, self.y, self.random_state)
        )

    def _probabilities(self) -> tuple[np.ndarray, np.ndarray]:
        return self._cached(
            "proba", lambda: likelihood.class_probabilities(self.X, self.y, self.n_jobs)
        )

    def _directional_overlap(self) -> np.ndarray:
        return self._cached("overlap", lambda: overlap.directional_overlap(self.X, self.y))

    def _build_dispatch(self) -> dict[str, Callable[[], np.ndarray]]:
        X, y = self.X, self.y
        return {
            "kDN": lambda: neighbors.kdn(self.cache.neighborhood(self.distance), y, self.k),
            "N1": lambda: neighbors.n1(self._matrix(), y),
            "N2": lambda: neighbors.n2(self._matrix(), y),
            "LSC": lambda: neighbors.lsc(self._matrix(), y),
            "LSR": lambda: neighbors.lsr(self._matrix(), y),
            "Harmfulness": lambda: neighbors.harmfulness(self._matrix(), y),
            "Usefulness": lambda: neighbors.usefulness(self._matrix(), y),
            "DS": lambda: trees.disjunct_size(self._full_tree(), X),
            "DCP": lambda: trees.disjunct_class_percentage(self._pruned_tree(), X, y),
            "TD_P": lambda: trees.tree_depth(self._pruned_tree(), X),
            "TD_U": lambda: trees.tree_depth(self._full_tree(), X),
            "CL": lambda: likelihood.class_likelihood(*self._probabilities(), y),
            "CLD": lambda: likelihood.class_likelihood_difference(*self._probabilities(), y),
            "MV": lambda: balance.minority_value(y),
            "CB": lambda: balance.class_balance(y),
            "F1": lambda: overlap.feature_overlap(X, y),
            "F2": lambda: self._directional_overlap().min(axis=1),
            "F3": lambda: self._directional_overlap().mean(axis=1),
            "F4": lambda: self._directional_overlap().max(axis=1),
        }

    def measure(self, name: str) -> np.ndarray:
        if name not in self._measures:
            raise KeyError(f"unknown classic measure {name!r}; expected one of {CLASSIC_MEASURES}")
        return np.asarray(self._measures[name](), dtype=float)

    def compute(self, names: Sequence[str] | None = None) -> pd.DataFrame:
        """One column per measure; a measure that fails is logged and left as NaN."""
        columns = {}
        for name in names or CLASSIC_MEASURES:
            try:
                columns[name] = self.measure(name)
            except KeyError:
                raise
            except Exception:  # noqa: BLE001 - one broken measure must not lose the others
                logger.exception("classic measure %s failed", name)
                columns[name] = np.full(len(self.y), np.nan)
        return pd.DataFrame(columns)


class ClassicSuite:
    """Hands out :class:`ClassicMeasure` objects that share one :class:`ClassicHardness`.

    The tree fits and the naive Bayes calibration are the expensive parts and several measures
    read them, so measures scoring the same arrays reuse one computation.
    """

    def __init__(self, distance: Metric = "dtw", k: int = 5, random_state: int | None = 0):
        self.distance = distance
        self.k = k
        self.random_state = random_state
        self._current: ClassicHardness | None = None
        self._inputs: tuple[np.ndarray, np.ndarray] | None = None

    def hardness(
        self, X: np.ndarray, y: np.ndarray, cache: DistanceCache | None
    ) -> ClassicHardness:
        if (
            self._current is None
            or self._inputs is None
            or self._inputs[0] is not X
            or self._inputs[1] is not y
        ):
            self._current = ClassicHardness(
                X, y, self.distance, cache, self.k, random_state=self.random_state
            )
            self._inputs = (X, y)
        return self._current

    def measures(self, names: Sequence[str] | None = None) -> list[ClassicMeasure]:
        chosen = CLASSIC_MEASURES if names is None else names
        return [ClassicMeasure(name, self) for name in chosen]


def classic_measures(
    distances: Sequence[Metric] = METRICS,
    names: Sequence[str] | None = None,
    k: int = 5,
    random_state: int | None = 0,
) -> list[ClassicMeasure]:
    """Classical measures as pipeline columns, the distance-based ones once per distance.

    ``kDN`` becomes ``kDN_euclidean`` and ``kDN_dtw``; measures that do not read a distance
    (trees, likelihood, balance, overlap) appear once under their own name.
    """
    names = list(names or CLASSIC_MEASURES)
    suites = [ClassicSuite(distance, k, random_state) for distance in distances]
    measures = [
        m for suite in suites for m in suite.measures([n for n in names if n in DISTANCE_BASED])
    ]
    return measures + suites[0].measures([n for n in names if n not in DISTANCE_BASED])


class ClassicMeasure(BaseTSMeasure):
    """One classical measure, as a column of the pipeline."""

    axis = "classic"

    def __init__(self, code: str, suite: ClassicSuite | None = None):
        if code not in CLASSIC_MEASURES:
            raise KeyError(f"unknown classic measure {code!r}; expected one of {CLASSIC_MEASURES}")
        self.code = code
        self.suite = suite if suite is not None else ClassicSuite()
        self.name = f"{code}_{self.suite.distance}" if code in DISTANCE_BASED else code

    @property
    def seed_dependent(self) -> bool:
        """Only the trees break ties at random; the other classical measures are deterministic."""
        return self.code in TREE_BASED

    def score(self, X, y, cache=None) -> np.ndarray:
        return self.suite.hardness(X, y, cache).measure(self.code)

    def __repr__(self) -> str:
        return f"ClassicMeasure({self.code!r}, distance={self.suite.distance!r})"

r"""Class likelihood (CL, CLD) and feature overlap (F1-F4) on temporal representations.

On the raw points of a series these measures treat every time step as an independent attribute,
which a phase shift or a warp reshuffles at once. Here they are computed on features that describe
*shape*, with the same definitions as the classical measures (calibrated Gaussian naive Bayes for
CL/CLD, per-feature class-overlap intervals for F1-F4):

``catch22``
    The 22 canonical descriptors.
``interval``
    Mean, standard deviation and slope of random intervals (Time Series Forest features).
``fourier``
    Magnitude of the discrete Fourier transform, so a circular shift leaves it unchanged.
``window``
    Mean and standard deviation of consecutive windows, a coarse view that keeps the time axis.
``minirocket``
    A small MiniRocket transform. Only CL and CLD use it: with hundreds of correlated kernels
    almost every feature overlaps somewhere, which makes F1-F4 uninformative.

All of them are computed in-sample, like their classical versions (PyHard convention), and the
features do not read the labels, so there is nothing to cross-fit.
"""

from __future__ import annotations

import numpy as np

from ...base import BaseTSMeasure
from ...classic import ClassicHardness
from ..tree.tree_space import tree_space_features

LIKELIHOOD_CODES: tuple[str, ...] = ("CL", "CLD")
OVERLAP_CODES: tuple[str, ...] = ("F1", "F2", "F3", "F4")

#: Spaces on which each family is computed.
LIKELIHOOD_SPACES: tuple[str, ...] = ("catch22", "interval", "fourier", "window", "minirocket")
OVERLAP_SPACES: tuple[str, ...] = ("catch22", "interval", "fourier", "window")
RANDOM_SPACES: tuple[str, ...] = ("interval", "minirocket")


def fourier_features(X: np.ndarray) -> np.ndarray:
    """Magnitudes of the real FFT of each series, without the constant term."""
    return np.abs(np.fft.rfft(X, axis=1))[:, 1:]


def window_features(X: np.ndarray) -> np.ndarray:
    """Mean and standard deviation of ``round(sqrt(T))`` consecutive windows."""
    n_windows = max(2, round(np.sqrt(X.shape[1])))
    windows = np.array_split(X, n_windows, axis=1)
    return np.column_stack([w.mean(axis=1) for w in windows] + [w.std(axis=1) for w in windows])


def space_features(X: np.ndarray, y: np.ndarray, space: str, random_state: int) -> np.ndarray:
    if space == "fourier":
        return fourier_features(X)
    if space == "window":
        return window_features(X)
    return tree_space_features(X, y, space, random_state)


class FeatureClassicsSuite:
    """Builds the features of one space once, for the measures that read them."""

    def __init__(self, space: str, random_state: int = 0):
        self.space = space
        self.random_state = random_state
        self._inputs: tuple[np.ndarray, np.ndarray] | None = None
        self._hardness: ClassicHardness | None = None

    def hardness(self, X: np.ndarray, y: np.ndarray) -> ClassicHardness:
        if self._hardness is None or self._inputs[0] is not X or self._inputs[1] is not y:
            features = space_features(X, y, self.space, self.random_state)
            self._hardness = ClassicHardness(
                features, y, "euclidean", random_state=self.random_state
            )
            self._inputs = (X, y)
        return self._hardness


class FeatureClassicMeasure(BaseTSMeasure):
    """One of CL, CLD, F1, F2, F3, F4 computed on a temporal representation."""

    axis = "transformed"

    def __init__(self, code: str, suite: FeatureClassicsSuite):
        if code not in LIKELIHOOD_CODES + OVERLAP_CODES:
            raise ValueError(f"unknown measure {code!r}")
        self.code = code
        self.suite = suite
        self.name = f"{code}_{suite.space}"

    @property
    def seed_dependent(self) -> bool:
        """Random intervals and MiniRocket kernels depend on the seed; the other spaces do not."""
        return self.suite.space in RANDOM_SPACES

    def score(self, X, y, cache=None) -> np.ndarray:
        return self.suite.hardness(X, y).measure(self.code)


def feature_classic_measures(random_state: int = 0) -> list[FeatureClassicMeasure]:
    """``CL_catch22``, ``CLD_fourier``, ``F2_window``, ... (26 columns)."""
    families = ((LIKELIHOOD_CODES, LIKELIHOOD_SPACES), (OVERLAP_CODES, OVERLAP_SPACES))
    suites = {s: FeatureClassicsSuite(s, random_state) for s in LIKELIHOOD_SPACES}
    return [
        FeatureClassicMeasure(code, suites[space])
        for codes, spaces in families
        for space in spaces
        for code in codes
    ]

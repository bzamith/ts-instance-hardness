r"""Perturbation sensitivity index (PSI).

An instance in the middle of its class does not change its predicted probabilities when the
signal is slightly perturbed; one near a decision boundary does. ``M`` perturbations of the series
(amplitude jitter plus a smooth local time warp) are scored by an anchor classifier, and

.. math::
    PSI(x) = \operatorname{std}\Big(\{P(y(x) \mid \tilde{x}_m)\}_{m=1}^{M}\Big)

measures how unstable the decision is. It does **not** detect an instance that is stably
misclassified: the probability of its true class is low and constant, so PSI is low. The anchor is
cross-fitted, so a series is perturbed and scored by a model that never saw it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ....distances import DistanceCache
from ...base import BaseTSMeasure
from .anchor import default_anchor, own_class_probabilities

N_WARP_KNOTS = 6


def time_warp(x: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    """Resample ``x`` along a smooth monotone path whose interior knots move by ~``strength * T``."""
    length = len(x)
    knots = np.linspace(0, length - 1, N_WARP_KNOTS)
    shifts = np.concatenate([[0.0], rng.normal(0, strength * length, N_WARP_KNOTS - 2), [0.0]])
    path = np.interp(np.arange(length), knots, np.clip(knots + shifts, 0, length - 1))
    return np.interp(np.maximum.accumulate(path), np.arange(length), x)


def perturb(
    x: np.ndarray, rng: np.random.Generator, n_perturbations: int, jitter: float, warp: float
) -> np.ndarray:
    """``n_perturbations`` noisy, locally warped copies of ``x``; ``jitter`` is relative to its std."""
    scale = (x.std() or 1.0) * jitter
    return np.stack(
        [time_warp(x, rng, warp) + rng.normal(0, scale, len(x)) for _ in range(n_perturbations)]
    )


class PerturbationSensitivity(BaseTSMeasure):
    """Dataset-level PSI, cross-fitted."""

    name = "PSI"
    axis = "transformed"

    def __init__(
        self,
        anchor_factory: Callable[[], object] = default_anchor,
        n_perturbations: int = 20,
        jitter: float = 0.05,
        warp: float = 0.05,
        n_splits: int = 5,
        random_state: int = 0,
    ):
        self.anchor_factory = anchor_factory
        self.n_perturbations = n_perturbations
        self.jitter = jitter
        self.warp = warp
        self.n_splits = n_splits
        self.random_state = random_state

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)

        def variants(i: int) -> np.ndarray:
            return perturb(X[i], rng, self.n_perturbations, self.jitter, self.warp)

        proba = own_class_probabilities(
            X, y, variants, self.anchor_factory, self.n_splits, self.random_state
        )
        return proba.std(axis=1)

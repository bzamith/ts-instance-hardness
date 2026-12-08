r"""Cost of simplification in line segments (:math:`IH_{ORS\_cost}`).

How many straight segments a series needs before an anchor classifier recognises its true class.
The piecewise-linear approximation with ``k`` segments is built by Ramer-Douglas-Peucker splitting
by count: starting from one segment, the point farthest from its chord is promoted to a knot until
there are ``k`` segments. The knots of ``k`` segments are those of ``k - 1``, plus one.

.. math::
    IH_{ORS\_cost}(x) = \frac{k_{\min}}{T}, \qquad
    k_{\min} = \min \{ k : M(\text{PLA}_k(x)) = y(x) \}

taken over a grid of ``k``, with ``k_min = T`` if no ``k`` of the grid works. Easy series are
recognised from a macro-trend of two or three segments, hard ones need morphological detail.
Note the direction: the score grows with ``k_min``, since a series that needs many segments is the
harder one. It differs from :class:`~tsihm.measures.LinearSimplificationFragility`, which asks how
much simplification the *original prediction* tolerates. The anchor is cross-fitted.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable

import numpy as np

from ....distances import DistanceCache
from ...base import BaseTSMeasure
from .anchor import default_anchor, own_class_probabilities

DEFAULT_SEGMENTS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def _worst_point(x: np.ndarray, low: int, high: int) -> tuple[float, int]:
    """Largest vertical deviation from the chord of ``x[low:high+1]`` and where it occurs."""
    inner = np.arange(low + 1, high)
    chord = x[low] + (x[high] - x[low]) * (inner - low) / (high - low)
    deviation = np.abs(x[low + 1 : high] - chord)
    worst = int(deviation.argmax())
    return float(deviation[worst]), low + 1 + worst


def knot_order(x: np.ndarray, n_knots: int) -> list[int]:
    """Interior knots in the order greedy RDP promotes them (at most ``n_knots``)."""
    order: list[int] = []
    heap: list[tuple[float, int, int, int]] = []

    def push(low: int, high: int) -> None:
        if high - low >= 2:
            deviation, at = _worst_point(x, low, high)
            heapq.heappush(heap, (-deviation, at, low, high))

    push(0, len(x) - 1)
    while heap and len(order) < n_knots:
        _, at, low, high = heapq.heappop(heap)
        order.append(at)
        push(low, at)
        push(at, high)
    return order


def pla(x: np.ndarray, order: list[int], segments: int) -> np.ndarray:
    """Piecewise-linear approximation of ``x`` with ``segments`` segments (fewer if none remain)."""
    knots = np.array(sorted([0, len(x) - 1, *order[: segments - 1]]))
    return np.interp(np.arange(len(x)), knots, x[knots])


class SimplificationCost(BaseTSMeasure):
    """Dataset-level :math:`IH_{ORS\\_cost}`."""

    name = "ORS_cost"
    axis = "transformed"

    def __init__(
        self,
        anchor_factory: Callable[[], object] = default_anchor,
        segments: tuple[int, ...] = DEFAULT_SEGMENTS,
        n_splits: int = 5,
        random_state: int = 0,
    ):
        self.anchor_factory = anchor_factory
        self.segments = tuple(sorted(segments))
        self.n_splits = n_splits
        self.random_state = random_state

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        length = X.shape[1]
        grid = np.array([k for k in self.segments if k < length])

        def variants(i: int) -> np.ndarray:
            order = knot_order(X[i], int(grid.max()) - 1)
            return np.stack([pla(X[i], order, k) for k in grid])

        _, recognised = own_class_probabilities(
            X,
            y,
            variants,
            self.anchor_factory,
            self.n_splits,
            self.random_state,
            return_correct=True,
        )
        first = np.where(recognised.any(axis=1), grid[recognised.argmax(axis=1)], length)
        return first / length

r"""Contrastive patch sensitivity (:math:`IH_{contrastive\_drop}`).

The central part of a series is replaced by the same part of its nearest like neighbour (NLN) and,
separately, of its nearest unlike neighbour (NUN), and an anchor classifier says how the probability
of the true class moves. For a series whose class is carried by that region, the NLN patch keeps
the probability high and the NUN patch lowers it, so

.. math::
    C(x) = P(y \mid x_{NLN}) - P(y \mid x_{NUN}) \in [-1, 1]

is large: the region discriminates the classes. Where it is small or negative the series sits in a
region that the classifier cannot separate by this evidence, so the score reverses it,

.. math::
    IH_{contrastive\_drop}(x) = \frac{1 - C(x)}{2} \in [0, 1].

The ratio :math:`C / P(y \mid x)` of the original proposal grows with *ease* and diverges as
:math:`P \to 0`, which is where the hard series are, so it is not used. Neighbours are found with DTW,
leave-one-out; the anchor is cross-fitted.

The score does not detect label noise: for a series with a wrong label the NLN carries the wrong class
and the NUN the real shape, so the contrast is large and the series looks easy. It measures how much
the central region separates the classes around the series, not whether the label fits. A class with a single series has no NLN and keeps itself.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ....distances import DistanceCache
from ...base import BaseTSMeasure
from .anchor import default_anchor, own_class_probabilities


def patch(x: np.ndarray, donor: np.ndarray, start: int, end: int) -> np.ndarray:
    out = x.copy()
    out[start:end] = donor[start:end]
    return out


class ContrastiveDrop(BaseTSMeasure):
    """Dataset-level :math:`IH_{contrastive\\_drop}`."""

    name = "ContrastiveDrop"
    axis = "transformed"

    def __init__(
        self,
        anchor_factory: Callable[[], object] = default_anchor,
        segment_fraction: float = 0.3,
        n_splits: int = 5,
        random_state: int = 0,
    ):
        if not 0.0 < segment_fraction < 1.0:
            raise ValueError(f"segment_fraction must be in (0, 1), got {segment_fraction}")
        self.anchor_factory = anchor_factory
        self.segment_fraction = segment_fraction
        self.n_splits = n_splits
        self.random_state = random_state

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        cache = cache if cache is not None else DistanceCache(X)
        D = cache.matrix("dtw").copy()
        np.fill_diagonal(D, np.inf)
        same = y[:, None] == y[None, :]
        nln = np.where(same, D, np.inf).argmin(axis=1)
        nun = np.where(~same, D, np.inf).argmin(axis=1)
        nln = np.where(np.isinf(np.where(same, D, np.inf).min(axis=1)), np.arange(len(y)), nln)

        length = X.shape[1]
        size = max(1, round(self.segment_fraction * length))
        start = (length - size) // 2

        def variants(i: int) -> np.ndarray:
            return np.stack(
                [
                    patch(X[i], X[nln[i]], start, start + size),
                    patch(X[i], X[nun[i]], start, start + size),
                ]
            )

        proba = own_class_probabilities(
            X, y, variants, self.anchor_factory, self.n_splits, self.random_state
        )
        return (1.0 - (proba[:, 0] - proba[:, 1])) / 2.0

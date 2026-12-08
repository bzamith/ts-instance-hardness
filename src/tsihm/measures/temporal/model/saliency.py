r"""Diffuse evidence: entropy of an occlusion saliency map (:math:`IH_{saliency}`).

A series whose class rests on one compact pattern has a concentrated saliency map; one the
classifier can only recognise from the whole signal has a diffuse map. The map comes from
occlusion with an anchor classifier: the series is cut into ``n_windows`` consecutive parts, each
replaced in turn by the straight line between its neighbours, and the saliency of a part is the
drop in the probability of the true class,

.. math::
    s_j = \lvert P(y \mid x) - P(y \mid x_{\setminus j}) \rvert, \qquad
    p_j = \frac{s_j}{\sum_k s_k}, \qquad
    IH_{saliency}(x) = -\frac{1}{\log n_{windows}} \sum_j p_j \log p_j

normalised to ``[0, 1]``. A series on which no occlusion changes anything has no evidence at all and
is taken as maximally diffuse (all ``p_j`` equal). The score says nothing about whether the
classification is right: a confidently wrong, localised decision has low entropy. The anchor is
cross-fitted.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ....distances import DistanceCache
from ...base import BaseTSMeasure
from .anchor import default_anchor, own_class_probabilities

NO_EVIDENCE = 1e-12


def occlude(x: np.ndarray, start: int, end: int) -> np.ndarray:
    """``x`` with ``x[start:end]`` replaced by the line joining its two neighbours."""
    out = x.copy()
    left = x[start - 1] if start > 0 else x[end]
    right = x[end] if end < len(x) else x[start - 1]
    out[start:end] = np.linspace(left, right, end - start + 2)[1:-1]
    return out


def normalized_entropy(saliency: np.ndarray) -> np.ndarray:
    """Entropy of each row of ``saliency`` as a distribution, divided by ``log(n_columns)``."""
    total = saliency.sum(axis=1, keepdims=True)
    uniform = np.full_like(saliency, 1.0 / saliency.shape[1])
    p = np.where(total > NO_EVIDENCE, saliency / np.maximum(total, NO_EVIDENCE), uniform)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(p), 0.0)
    return -terms.sum(axis=1) / np.log(saliency.shape[1])


class SaliencyEntropy(BaseTSMeasure):
    """Dataset-level :math:`IH_{saliency}`, cross-fitted."""

    name = "Saliency"
    axis = "transformed"

    def __init__(
        self,
        anchor_factory: Callable[[], object] = default_anchor,
        n_windows: int = 20,
        n_splits: int = 5,
        random_state: int = 0,
    ):
        self.anchor_factory = anchor_factory
        self.n_windows = n_windows
        self.n_splits = n_splits
        self.random_state = random_state

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        n_windows = min(self.n_windows, X.shape[1])
        edges = np.linspace(0, X.shape[1], n_windows + 1).astype(int)

        def variants(i: int) -> np.ndarray:
            parts = [occlude(X[i], a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
            return np.stack([X[i], *parts])

        proba = own_class_probabilities(
            X, y, variants, self.anchor_factory, self.n_splits, self.random_state
        )
        return normalized_entropy(np.abs(proba[:, :1] - proba[:, 1:]))

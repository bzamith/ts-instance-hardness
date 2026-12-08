r"""Distance disagreement score (DDS).

A series is geometrically ambiguous when different distances disagree about which instance of
another class is closest. For each metric the nearest unlike neighbour (NUN) is found, and DDS
measures how much their identities diverge: 0 when every metric picks the same NUN, 1 when
they all pick different ones.

Note that :math:`\mathbb{I}(y(NUN_d(x)) \neq y(x))` is identically 1 (a NUN is, by definition,
of another class), so the score is built from the *identity* of the NUN, as the concept of the
measure describes:

.. math::
    DDS(x) = \frac{|\mathcal{D}| - \max_j m_j}{|\mathcal{D}| - 1}

where :math:`m_j` is the number of metrics choosing instance :math:`j` as NUN.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ....distances import METRICS, DistanceCache, pairwise
from ...base import BaseTSMeasure


def _disagreement_from_choices(choices: np.ndarray) -> np.ndarray:
    """``choices[m, i]`` is the NUN picked by metric ``m`` for instance ``i``."""
    n_metrics, n = choices.shape
    agreement = np.empty(n)
    for i in range(n):
        agreement[i] = np.unique(choices[:, i], return_counts=True)[1].max()
    return (n_metrics - agreement) / (n_metrics - 1)


def _require_several(metrics: Sequence[str]) -> None:
    if len(metrics) < 2:
        raise ValueError("DDS compares geometries and needs at least two metrics")


def distance_disagreement_score(
    x: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    metrics: Sequence[str] = METRICS,
    *,
    label: int,
) -> float:
    """0.0 when every metric agrees on the nearest unlike neighbour, 1.0 when none does."""
    _require_several(metrics)
    y_train = np.asarray(y_train)
    unlike = np.flatnonzero(y_train != label)
    if len(unlike) == 0:
        return 0.0
    choices = np.array(
        [[unlike[pairwise(x[None], X_train[unlike], metric)[0].argmin()]] for metric in metrics]
    )
    return float(_disagreement_from_choices(choices)[0])


class DistanceDisagreement(BaseTSMeasure):
    """Dataset-level DDS, leave-one-out."""

    name = "DDS"
    axis = "raw"

    def __init__(self, metrics: Sequence[str] = METRICS):
        _require_several(metrics)
        self.metrics = tuple(metrics)

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        cache = cache if cache is not None else DistanceCache(X)
        different = y[:, None] != y[None, :]
        choices = np.array(
            [
                np.where(different, cache.matrix(metric), np.inf).argmin(axis=1)
                for metric in self.metrics
            ]
        )
        return _disagreement_from_choices(choices)

    def __repr__(self) -> str:
        return f"DistanceDisagreement(metrics={self.metrics})"

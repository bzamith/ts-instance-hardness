"""The contract shared by every instance hardness measure."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np

from ..distances import DistanceCache


class BaseTSMeasure(ABC):
    """Scores every instance of a labelled time series dataset; higher means harder.

    Scores are only meant to be compared by rank, so measures bounded in ``[0, 1]`` and
    unbounded ones (reconstruction error, outlier factors) are treated alike downstream.

    Measures that compare an instance with the rest of the dataset do so leave-one-out: the
    score of instance ``i`` never reads ``X[i]`` as one of its own neighbours or references.
    """

    #: Column name in result tables.
    name: ClassVar[str]
    #: ``"classic"``, ``"raw"`` (axis 1) or ``"transformed"`` (axis 2).
    axis: ClassVar[str]
    #: Bumped when the definition changes, so that scores stored by an older one are recomputed.
    version: ClassVar[int] = 1

    @property
    def seed_dependent(self) -> bool:
        """Whether the score changes with the seed (a random model, sample or projection).

        A measure that is a deterministic function of the dataset gives the same scores for every
        seed, so a run of another seed can lend them. By default a measure is taken to depend on
        the seed if it, or the suite it reads from, holds a ``random_state``.
        """
        return any(
            getattr(holder, "random_state", None) is not None
            for holder in (self, getattr(self, "suite", None))
        )

    @abstractmethod
    def score(self, X: np.ndarray, y: np.ndarray, cache: DistanceCache | None = None) -> np.ndarray:
        """Hardness of each instance, shape ``(n,)``.

        ``cache`` lets a pipeline share distance matrices between measures; measures that
        need distances build their own when it is ``None``.
        """

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

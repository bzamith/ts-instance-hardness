"""Runs a set of measures over one dataset, timing each one."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..distances import DistanceCache, Metric
from .base import BaseTSMeasure
from .classic import classic_measures
from .temporal import (
    BadHubness,
    ContrastiveDrop,
    DistanceDisagreement,
    FeatureSpaceHardness,
    GraphDiffusion,
    HybridN2,
    IntraclassElasticity,
    LatentOutlierScore,
    LinearSimplificationFragility,
    MatrixProfileDiscord,
    MatrixProfileOutlier,
    MultiMetricConsensus,
    MultiResolutionHardness,
    MultiScaleTemporalKDN,
    MultiScaleTemporalLSC,
    PerturbationSensitivity,
    PrototypeMargin,
    RidgeLeaveOneOut,
    RocketSpaceKDN,
    SaliencyEntropy,
    SaxVocabularyHardness,
    ShapeletConflict,
    ShiftInvariantTemporalKDN,
    ShiftInvariantTemporalN2,
    SimplificationCost,
    TemporalKDN,
    TimeFrequencyOverlap,
    WeightedNeighborhoodEntropy,
    feature_classic_measures,
    temporal_tree_measures,
    tree_space_measures,
)

logger = logging.getLogger(__name__)


class MeasureError(RuntimeError):
    """A measure failed on a dataset."""


def ts_ihm_measures(random_state: int = 0) -> list[BaseTSMeasure]:
    """The ten TS-IHM measures: five on the raw series, five on a transformed space."""
    return [
        TemporalKDN(),
        DistanceDisagreement(),
        IntraclassElasticity(),
        BadHubness(),
        FeatureSpaceHardness(),
        TimeFrequencyOverlap(),
        ShapeletConflict(random_state=random_state),
        LinearSimplificationFragility(random_state=random_state),
        LatentOutlierScore(random_state=random_state),
        MatrixProfileOutlier(),
    ]


#: Distances, besides DTW, that the multi-scale window measures are also computed with.
WINDOW_DISTANCES: tuple[Metric, ...] = ("msm", "erp", "sbd")


def window_distance_variants() -> list[BaseTSMeasure]:
    """mTKDN, mTLSC and mTN2 with each of :data:`WINDOW_DISTANCES` inside the windows."""
    return [
        measure(distance=distance)
        for distance in WINDOW_DISTANCES
        for measure in (
            MultiScaleTemporalKDN,
            MultiScaleTemporalLSC,
            lambda distance: MultiScaleTemporalLSC(local_measure="n2", distance=distance),
        )
    ]


def proposed_measures(random_state: int = 0) -> list[BaseTSMeasure]:
    """Measures designed to track the pool's errors: multi-scale TKDN, soft neighbourhood
    uncertainty, MiniRocket-space neighbourhoods, perturbation sensitivity, and the tree measures
    on temporal representations (shapelet, interval, catch22, MiniRocket), and CL/CLD/F1-F4 on
    catch22, interval, Fourier and window features."""
    return [
        MultiScaleTemporalKDN(),
        MultiScaleTemporalLSC(),
        MultiScaleTemporalLSC(local_measure="n2"),
        *window_distance_variants(),
        WeightedNeighborhoodEntropy(target="entropy"),
        WeightedNeighborhoodEntropy(target="own_class"),
        RocketSpaceKDN(),
        HybridN2(),
        PerturbationSensitivity(random_state=random_state),
        *tree_space_measures(random_state=random_state),
        *temporal_tree_measures(random_state=random_state),
        *feature_classic_measures(random_state=random_state),
        SaxVocabularyHardness(),
        SaliencyEntropy(random_state=random_state),
        MatrixProfileDiscord(),
        SimplificationCost(random_state=random_state),
        ContrastiveDrop(random_state=random_state),
        ShiftInvariantTemporalKDN(),
        ShiftInvariantTemporalN2(),
        MultiMetricConsensus("kdn"),
        MultiMetricConsensus("lsc"),
        PrototypeMargin("medoid"),
        PrototypeMargin("dba", random_state=random_state),
        GraphDiffusion(),
        MultiResolutionHardness("lsc"),
        RidgeLeaveOneOut(random_state=random_state),
    ]


def default_measures(
    random_state: int = 0,
    classic: bool = True,
    distances: Sequence[Metric] = ("euclidean", "dtw"),
) -> list[BaseTSMeasure]:
    """Classical measures (neighbourhood ones under each of ``distances``), the TS-IHM ten and the proposals."""
    base = classic_measures(distances, random_state=random_state) if classic else []
    return base + ts_ihm_measures(random_state) + proposed_measures(random_state)


@dataclass
class HardnessEvaluator:
    """Computes every measure on a dataset, sharing one distance cache.

    Attributes
    ----------
    timings : dict
        Seconds each measure took on the last call to :meth:`compute`. A measure that uses a
        distance matrix computed earlier does not pay for it, so a timing is the cost *given*
        the shared matrices; time a measure alone for its stand-alone cost.
    """

    measures: Sequence[BaseTSMeasure]
    on_error: str = "raise"
    timings: dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self):
        if self.on_error not in ("raise", "nan"):
            raise ValueError(f"on_error must be 'raise' or 'nan', got {self.on_error!r}")
        names = [m.name for m in self.measures]
        if len(set(names)) != len(names):
            raise ValueError(f"measure names must be unique, got {names}")

    def compute(
        self,
        X: np.ndarray,
        y: np.ndarray,
        on_result: Callable[[str, np.ndarray], None] | None = None,
    ) -> pd.DataFrame:
        """Every measure as a column. ``on_result(name, scores)`` is called as each one finishes, so a
        caller can keep what is done if a later measure fails or the run is interrupted."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        cache = DistanceCache(X)
        columns, self.timings = {}, {}
        for measure in self.measures:
            started = time.perf_counter()
            try:
                columns[measure.name] = np.asarray(measure.score(X, y, cache), dtype=float)
            except Exception as error:
                if self.on_error == "raise":
                    raise MeasureError(f"{measure.name} failed: {error}") from error
                logger.exception("measure %s failed", measure.name)
                columns[measure.name] = np.full(len(y), np.nan)
            self.timings[measure.name] = time.perf_counter() - started
            if on_result is not None:
                on_result(measure.name, columns[measure.name])
        return pd.DataFrame(columns)

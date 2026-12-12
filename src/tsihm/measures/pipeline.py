"""Runs a set of measures over one dataset, timing each one."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..distances import METRICS, DistanceCache, Metric
from .base import BaseTSMeasure
from .classic import classic_measures
from .temporal import (
    BadHubness,
    ContrastiveDrop,
    DistanceDisagreement,
    FeatureSpaceHardness,
    GraphDiffusion,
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


def distance_variants(distances: Sequence[Metric] = METRICS) -> list[BaseTSMeasure]:
    """The measures that read a distance, under each distance but DTW, which the base lists use.

    Measures that are tied to one distance (intraclass elasticity, DBA, the shift-invariant ones)
    or that already combine several (DDS, the consensus ones) are not repeated here.
    """
    variants: list[BaseTSMeasure] = []
    for distance in distances:
        if distance == "dtw":
            continue
        variants += [
            TemporalKDN(distance=distance),
            BadHubness(metric=distance),
            WeightedNeighborhoodEntropy(metric=distance, target="entropy"),
            WeightedNeighborhoodEntropy(metric=distance, target="own_class"),
            GraphDiffusion(metric=distance),
            PrototypeMargin("medoid", metric=distance),
            MultiScaleTemporalKDN(distance=distance),
            MultiScaleTemporalLSC(distance=distance),
            MultiScaleTemporalLSC(local_measure="n2", distance=distance),
        ]
    return variants


def proposed_measures(random_state: int = 0) -> list[BaseTSMeasure]:
    """Measures designed to track the pool's errors: multi-scale TKDN, soft neighbourhood
    uncertainty, MiniRocket-space neighbourhoods, perturbation sensitivity, and the tree measures
    on temporal representations (shapelet, interval, catch22, MiniRocket), and CL/CLD/F1-F4 on
    catch22, interval, Fourier and window features."""
    return [
        MultiScaleTemporalKDN(),
        MultiScaleTemporalLSC(),
        MultiScaleTemporalLSC(local_measure="n2"),
        WeightedNeighborhoodEntropy(target="entropy"),
        WeightedNeighborhoodEntropy(target="own_class"),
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
    distances: Sequence[Metric] = METRICS,
) -> list[BaseTSMeasure]:
    """Classical measures, the TS-IHM ten and the proposals; every one that reads a distance runs
    under each of ``distances``."""
    base = classic_measures(distances, random_state=random_state) if classic else []
    return (
        base
        + ts_ihm_measures(random_state)
        + proposed_measures(random_state)
        + distance_variants(distances)
    )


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

"""Does a measure find *where* a series is in conflict, and *which* series are?

The temporal profile :math:`h_x(t)` of TKDN claims to say where a series is confused with other
classes. On series whose conflict region is planted (:func:`~study.validation.make_local_conflict`)
that claim can be checked, per series, as the AUC of the profile for telling the conflict region from
the rest. A constant profile, such as a whole-series kDN spread over time, scores 0.5 by construction.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from study.settings import SEEDS
from study.validation.synthetic import make_local_conflict
from tsihm.measures.base import BaseTSMeasure
from tsihm.measures.classic import neighbors
from tsihm.measures.temporal import TemporalKDN
from tsihm.measures.temporal.neighborhood.temporal_kdn import windowed_profile

Profile = Callable[[np.ndarray, np.ndarray], np.ndarray]


def detection_auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """Probability that a random positive outranks a random negative; ties count one half."""
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def localisation_scores(profile: np.ndarray, conflict: np.ndarray) -> dict[str, float]:
    """How well each row of ``profile`` points at the ``True`` part of the same row of ``conflict``.

    Only rows with some conflict are read. ``auc`` is the mean per-series AUC; ``hit_rate`` the share
    of series whose profile peaks (first maximum) inside the region; ``contrast`` the mean profile
    inside minus outside.
    """
    rows = np.flatnonzero(conflict.any(axis=1))
    aucs = [detection_auc(profile[i], conflict[i]) for i in rows]
    hits = [conflict[i, int(profile[i].argmax())] for i in rows]
    contrast = [profile[i][conflict[i]].mean() - profile[i][~conflict[i]].mean() for i in rows]
    return {
        "auc": float(np.nanmean(aucs)),
        "hit_rate": float(np.mean(hits)),
        "contrast": float(np.mean(contrast)),
    }


def tkdn_profile(window: int, k: int = 5) -> Profile:
    return lambda X, y: TemporalKDN(window_size=window, k=k).profile(X, y)


def tlsc_profile(window: int) -> Profile:
    return lambda X, y: windowed_profile(X, y, window, max(1, window // 2), neighbors.lsc)


def localisation_grid(
    conflict_widths: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
    window_fractions: Sequence[float] = (0.05, 0.10, 0.20, 0.40),
    profiles: Mapping[str, Callable[[int], Profile]] | None = None,
    seeds: Sequence[int] = SEEDS,
    **generator,
) -> pd.DataFrame:
    """Localisation of each profile, for every width of the conflict and every window size.

    The interesting cell is the diagonal: a window about as wide as the conflict. Too narrow reads
    noise, too wide dilutes the conflict with the evidence around it, which is what multi-scale
    blending is meant to absorb.
    """
    profiles = profiles or {"TKDN": tkdn_profile, "TLSC": tlsc_profile}
    rows = []
    for width in conflict_widths:
        for seed in seeds:
            data = make_local_conflict(conflict_width=width, seed=seed, **generator)
            length = data.X.shape[1]
            for fraction in window_fractions:
                window = max(4, round(fraction * length))
                for name, build in profiles.items():
                    result = localisation_scores(build(window)(data.X, data.y), data.conflict)
                    rows.append(
                        {
                            "profile": name,
                            "conflict_width": width,
                            "window_fraction": fraction,
                            "seed": seed,
                            **result,
                        }
                    )
    table = pd.DataFrame(rows)
    return (
        table.groupby(["profile", "conflict_width", "window_fraction"], as_index=False)
        .mean(numeric_only=True)
        .drop(columns="seed")
    )


def local_conflict_detection(
    measures: Sequence[BaseTSMeasure],
    conflict_widths: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
    seeds: Sequence[int] = SEEDS,
    **generator,
) -> pd.DataFrame:
    """AUC of each measure for flagging the hybrid series, by width of the conflict.

    A measure that sees the series as a whole dilutes a short conflict; one that reads it by windows
    should keep it. Rows are measures, columns widths.
    """
    from tsihm.distances import DistanceCache

    table = {}
    for width in conflict_widths:
        aucs: dict[str, list[float]] = {m.name: [] for m in measures}
        for seed in seeds:
            data = make_local_conflict(conflict_width=width, seed=seed, **generator)
            cache = DistanceCache(data.X)
            for measure in measures:
                aucs[measure.name].append(
                    detection_auc(measure.score(data.X, data.y, cache), data.hybrid)
                )
        table[width] = {name: float(np.mean(values)) for name, values in aucs.items()}
    return pd.DataFrame(table)

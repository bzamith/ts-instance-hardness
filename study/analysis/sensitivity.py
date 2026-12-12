"""Is the best window measure a lucky setting?

A window measure (mTKDN, mTLSC or mTN2) has a handful of choices: the window scales, the weight
``alpha`` between the peak and the mean of a profile, the stride between windows and the distance
inside them. Each is varied here on its own, from the default of the measure, and the scales are
crossed with ``alpha``. The profile of a window size is computed once and shared between the
settings that use it, and each dataset's scores are kept on disk so an interrupted run resumes.

The distance is not recomputed: the main experiment already has every window measure under DTW, MSM,
ERP and SBD. The family is the best window measure of the main experiment unless ``--family`` says.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from study.analysis.focus import PRIMARY, WINDOW_FAMILIES, best_window_family
from study.analysis.runs import correlation_tables, rho_by_variant
from study.settings import ROOT, SEEDS
from tsihm.data import add_dataset_filter, completed, load_ucr
from tsihm.evaluation.statistics import paired_comparison
from tsihm.measures.classic import neighbors
from tsihm.measures.pipeline import WINDOW_DISTANCES
from tsihm.measures.temporal.neighborhood.multiscale_tkdn import MultiScaleProfile, window_sizes
from tsihm.measures.temporal.neighborhood.temporal_kdn import TemporalKDN, windowed_profile

DEFAULT_SCALES = (0.05, 0.10, 0.20, 0.40)
DEFAULT_ALPHA = 0.5
DEFAULT_STRIDE = 0.5

SCALES = {
    "mid": (0.10, 0.20),
    "default": DEFAULT_SCALES,
    "fine": (0.05, 0.10, 0.15, 0.20, 0.30, 0.40),
    "wide": (0.025, 0.05, 0.10, 0.20, 0.40, 0.80),
}
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
STRIDES = (0.25, 0.5, 1.0)

LOCAL_SCORES = {"lsc": neighbors.lsc, "n2": neighbors.n2}


def settings() -> dict[str, tuple[tuple[float, ...], float, float]]:
    """``name -> (scales, alpha, stride)``: one factor at a time, then scales x alpha."""
    chosen: dict[str, tuple[tuple[float, ...], float, float]] = {}
    for tag, scales in SCALES.items():
        for alpha in ALPHAS:
            chosen[f"scales={tag}, alpha={alpha}"] = (scales, alpha, DEFAULT_STRIDE)
    for stride in (s for s in STRIDES if s != DEFAULT_STRIDE):
        chosen[f"stride={stride}"] = (DEFAULT_SCALES, DEFAULT_ALPHA, stride)
    return chosen


def default_name() -> str:
    return f"scales=default, alpha={DEFAULT_ALPHA}"


def window_profile(
    family: str, X: np.ndarray, y: np.ndarray, window: int, stride: int
) -> np.ndarray:
    if family == "kdn":
        return TemporalKDN(window_size=window, stride=stride).profile(X, y)
    return windowed_profile(X, y, window, stride, LOCAL_SCORES[family])


def variant_scores(family: str, X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Score of every setting on one dataset, one column per setting."""
    profiles: dict[tuple[int, int], np.ndarray] = {}

    def profile(window: int, stride: float) -> np.ndarray:
        step = max(1, int(stride * window))
        if (window, step) not in profiles:
            profiles[window, step] = window_profile(family, X, y, window, step)
        return profiles[window, step]

    scores = {}
    for name, (scales, alpha, stride) in settings().items():
        blender = MultiScaleProfile(scales, alpha)
        scores[name] = blender.blend(
            [profile(window, stride) for window in window_sizes(X.shape[1], scales)]
        )
    return pd.DataFrame(scores)


def distance_columns(table: pd.DataFrame, family: str) -> pd.DataFrame:
    """The window measure under each distance, from the main experiment (its DTW column is the default)."""
    stem = WINDOW_FAMILIES[family]
    columns = {"dtw": stem, **{d: f"{stem}_{d}" for d in WINDOW_DISTANCES}}
    return pd.DataFrame({f"distance={d}": table[c] for d, c in columns.items() if c in table})


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Mean rho of each setting and its paired difference to the default, Holm-corrected."""
    baseline = "distance=dtw" if "distance=dtw" in table else default_name()
    versus = paired_comparison(table, [c for c in table if c != baseline], baseline)
    summary = pd.DataFrame({"mean_rho": table.mean(), "worst": table.min()})
    return summary.join(versus[["mean_diff", "wins", "losses", "p_holm"]]).sort_values(
        "mean_rho", ascending=False
    )


def sensitivity_rho(
    artifacts: Path,
    family: str,
    datasets: Sequence[str],
    seeds: Sequence[int],
    load: Callable[[str], tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Per reference, rho of every setting and distance (rows: datasets, columns: settings)."""
    load = load or (lambda name: (lambda d: (d.X, d.y))(load_ucr(name)))
    computed = rho_by_variant(
        artifacts,
        artifacts / "sensitivity" / family,
        datasets,
        seeds,
        partial(variant_scores, family),
        load,
    )
    main = correlation_tables(artifacts)
    return {
        kind: table.join(distance_columns(main[kind].loc[list(datasets)], family))
        for kind, table in computed.items()
        if kind in main
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--family", choices=list(WINDOW_FAMILIES), default=None)
    parser.add_argument(
        "--max-instances",
        type=int,
        default=1000,
        help="larger datasets are left out (O(n^2) per window)",
    )
    add_dataset_filter(parser)
    args = parser.parse_args(argv)

    main_table = correlation_tables(args.artifacts)[PRIMARY]
    family = args.family or best_window_family(main_table)
    print(f"window family: {WINDOW_FAMILIES[family]}")
    datasets = completed(args.artifacts, args.datasets, args.seeds)
    sizes = {
        n: len(pd.read_csv(args.artifacts / f"seed={args.seeds[0]}" / n / "references.csv"))
        for n in datasets
    }
    left_out = [n for n, size in sizes.items() if size > args.max_instances]
    if left_out:
        print(f"left out ({args.max_instances} series at most): {', '.join(left_out)}")
    datasets = [n for n in datasets if n not in left_out]
    for kind, table in sensitivity_rho(args.artifacts, family, datasets, args.seeds).items():
        summary = summarise(table)
        summary.to_csv(args.artifacts / "sensitivity" / f"{family}_{kind}.csv")
        print(f"\n{'=' * 8} reference: {kind} {'=' * 8}\n{summary.round(3).to_string()}")


if __name__ == "__main__":
    main()

"""What each measure and the pool cost, as evidence that a cheap measure is worth having.

The measures of a run share a distance cache, so the ``timings.csv`` of a run gives the cost of a
measure *given* the matrices an earlier one computed: the first DTW measure pays for the DTW matrix
and the others do not. The cost of a measure on its own, which is what to compare with the pool, is
measured here: each measure with a fresh cache, as the minimum of ``repeats`` runs, as in the
multi-target protocol. Keep the machine otherwise idle.

The pool's time is recorded when it is run (``pool_timings.csv``). For a pool run before that was
recorded, :func:`estimate_pool_seconds` times one outer fold of each member and multiplies by the
number of folds, which costs about a fifth of rerunning the pool.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from study.progress import Progress
from study.settings import ROOT, SEEDS
from tsihm.data import TimeSeriesDataset, add_dataset_arguments, load_ucr, selected_datasets
from tsihm.distances import DistanceCache
from tsihm.measures import default_measures
from tsihm.pool import default_pool
from tsihm.pool.classifiers import fast_pool


def time_measures(
    dataset: TimeSeriesDataset,
    seed: int = 0,
    repeats: int = 3,
    names: Sequence[str] | None = None,
) -> pd.Series:
    """Seconds each measure takes alone (fresh distance cache and suites), best of ``repeats``."""
    wanted = names if names is not None else [m.name for m in default_measures(seed)]
    seconds = {}
    for name in wanted:
        runs = []
        for _ in range(repeats):
            measure = next(m for m in default_measures(seed) if m.name == name)
            started = time.perf_counter()
            measure.score(dataset.X, dataset.y, DistanceCache(dataset.X))
            runs.append(time.perf_counter() - started)
        seconds[name] = min(runs)
    return pd.Series(seconds, name="seconds")


def estimate_pool_seconds(
    dataset: TimeSeriesDataset, seed: int = 0, fast: bool = False, cv: int = 5
) -> pd.Series:
    """Estimated seconds of the full cross-validated pool: one fold of each member times ``cv``."""
    pool = fast_pool(seed) if fast else default_pool(seed)
    train, test = next(
        iter(StratifiedKFold(cv, shuffle=True, random_state=seed).split(dataset.X, dataset.y))
    )
    seconds = {}
    for name, estimator in pool:
        started = time.perf_counter()
        fitted = clone(estimator).fit(dataset.X[train], dataset.y[train])
        fitted.predict_proba(dataset.X[test])
        seconds[name] = (time.perf_counter() - started) * cv
    return pd.Series(seconds, name="seconds")


def summary(measure_seconds: pd.Series, pool_seconds: float) -> pd.DataFrame:
    """Each measure's cost alone, and as a fraction of the whole pool."""
    table = measure_seconds.to_frame("seconds")
    table["share_of_pool"] = table["seconds"] / pool_seconds
    return table.sort_values("seconds")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_dataset_arguments(parser)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--measures", nargs="+", default=None, help="names; default: all")
    parser.add_argument("--fast", action="store_true", help="time the three-member pool")
    args = parser.parse_args(argv)

    names = selected_datasets(args)
    progress = Progress(len(names) * len(args.seeds), "timing")
    for name in names:
        dataset = load_ucr(name)
        for seed in args.seeds:
            folder = args.out / f"seed={seed}" / name
            folder.mkdir(parents=True, exist_ok=True)
            recorded = folder / "pool_timings.csv"
            if recorded.exists():
                pool = pd.read_csv(recorded, index_col=0)["seconds"]
            else:
                pool = estimate_pool_seconds(dataset, seed, args.fast)
                pool.rename_axis("model").to_csv(folder / "pool_timing_estimate.csv")
            alone = time_measures(dataset, seed, args.repeats, args.measures)
            alone.rename_axis("measure").to_csv(folder / "timing_standalone.csv")
            print(
                f"\n{name} (seed {seed}): pool {pool.sum():.1f}s ({'recorded' if recorded.exists() else 'estimated'})"
            )
            print(summary(alone, pool.sum()).round(4).tail(8).to_string())
            progress.step(f"{name} seed {seed}")


if __name__ == "__main__":
    main()

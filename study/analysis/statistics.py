"""How certain are the differences between measures?

From the per-dataset correlation tables of the main experiment:

* a bootstrap interval, resampling datasets, for the mean rho of every measure and for the gain of
  every TS-IHM measure over the strongest classical one (chosen leave-one-out, as in the report),
* the average ranks and the Nemenyi critical difference, with the groups of measures a critical
  difference cannot tell apart (what a critical-difference diagram draws),
* how the variation of rho splits between datasets and seeds, from the per-seed correlations.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from study.analysis.report import compare, families
from study.analysis.runs import correlation_tables, iter_runs
from study.settings import ROOT, SEEDS
from tsihm.data import add_dataset_filter, completed
from tsihm.evaluation import spearman_against_reference
from tsihm.evaluation.statistics import leave_one_out_best
from tsihm.reference import REFERENCES

RESAMPLES = 5000


def bootstrap_interval(
    values: np.ndarray, level: float = 0.95, resamples: int = RESAMPLES, seed: int = 0
) -> np.ndarray:
    """Percentile interval of the column means of ``values`` (datasets x quantities), resampling rows."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(values), size=(resamples, len(values)))
    means = np.nanmean(values[rows], axis=1)
    tail = (1 - level) / 2 * 100
    return np.nanpercentile(means, [tail, 100 - tail], axis=0).T


def mean_intervals(table: pd.DataFrame) -> pd.DataFrame:
    """Mean rho of each measure with its bootstrap interval, best first."""
    table = table.dropna(axis=1, how="all")
    bounds = bootstrap_interval(table.to_numpy())
    result = pd.DataFrame(
        {"mean_rho": table.mean(), "low": bounds[:, 0], "high": bounds[:, 1]}, index=table.columns
    )
    return result.sort_values("mean_rho", ascending=False)


def gain_intervals(table: pd.DataFrame) -> pd.DataFrame:
    """Gain of each TS-IHM measure over the strongest classical one, with its bootstrap interval."""
    table = table.dropna(axis=1, how="all")
    group = families(table.columns)
    classic = [c for c in table if group.get(c) == "classic"]
    proposed = [c for c in table if group.get(c) in ("raw", "transformed")]
    baseline = leave_one_out_best(table, classic)
    gains = table[proposed].sub(baseline, axis=0)
    bounds = bootstrap_interval(gains.to_numpy())
    result = pd.DataFrame(
        {"mean_gain": gains.mean(), "low": bounds[:, 0], "high": bounds[:, 1]}, index=proposed
    )
    result["excludes_zero"] = (result["low"] > 0) | (result["high"] < 0)
    return result.sort_values("mean_gain", ascending=False)


def indistinguishable_groups(average_ranks: pd.Series, critical_difference: float) -> pd.DataFrame:
    """For each measure, how many others a critical difference cannot separate from it.

    ``average_ranks`` is smaller-is-better as in the Friedman table. The groups are the maximal runs
    of consecutive measures whose ranks span at most the critical difference, as in the usual diagram.
    """
    ordered = average_ranks.sort_values()
    values = ordered.to_numpy()
    rows = []
    for position, name in enumerate(ordered.index):
        reach = int(np.searchsorted(values, values[position] + critical_difference, side="right"))
        rows.append(
            {"measure": name, "rank": values[position], "group_end": ordered.index[reach - 1]}
        )
    return pd.DataFrame(rows).set_index("measure")


def variance_components(
    artifacts: Path, datasets: Sequence[str], seeds: Sequence[int]
) -> dict[str, pd.DataFrame]:
    """Variance of rho between datasets and between seeds within a dataset, per measure.

    ``seed_share`` is the part of the variation of rho that is the seed's: close to zero means that
    one seed per dataset would have told the same story.
    """
    per_seed: dict[str, dict[tuple[str, int], pd.Series]] = {kind: {} for kind in REFERENCES}
    for name, seed, measures, references in iter_runs(artifacts, datasets, seeds):
        for kind in REFERENCES:
            per_seed[kind][name, seed] = spearman_against_reference(measures, references[kind])
    result = {}
    for kind, rhos in per_seed.items():
        cube = pd.concat(rhos, names=["dataset", "seed"]).unstack().sort_index()
        values = cube.to_numpy().reshape(len(datasets), len(seeds), -1)
        within = np.nanmean(np.nanvar(values, axis=1, ddof=1), axis=0)
        between = np.nanvar(np.nanmean(values, axis=1), axis=0, ddof=1) - within / len(seeds)
        between = np.clip(between, 0.0, None)
        share = within / (within + between)
        result[kind] = pd.DataFrame(
            {"var_dataset": between, "var_seed": within, "seed_share": share}, index=cube.columns
        ).sort_values("var_seed")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    args = parser.parse_args(argv)

    out = args.artifacts / "statistics"
    out.mkdir(parents=True, exist_ok=True)
    for kind, table in correlation_tables(args.artifacts).items():
        mean_intervals(table).to_csv(out / f"mean_rho_{kind}.csv")
        gains = gain_intervals(table)
        gains.to_csv(out / f"gain_{kind}.csv")
        print(f"\n{'=' * 8} reference: {kind} {'=' * 8}")
        print("gain over the strongest classical measure, 95% bootstrap interval:")
        print(gains.head(8).round(3).to_string())
        results = compare(table)
        if "ranks" in results:
            groups = indistinguishable_groups(
                results["ranks"]["average_rank"], results["critical_difference"]
            )
            groups.to_csv(out / f"ranks_{kind}.csv")
            print(f"\nNemenyi critical difference: {results['critical_difference']:.2f}")

    datasets = completed(args.artifacts, args.datasets, args.seeds)
    for kind, table in variance_components(args.artifacts, datasets, args.seeds).items():
        table.to_csv(out / f"variance_{kind}.csv")
        print(
            f"\nshare of the variation of rho that is the seed's, reference {kind}: "
            f"median {table['seed_share'].median():.3f}, largest {table['seed_share'].max():.3f}"
        )


if __name__ == "__main__":
    main()

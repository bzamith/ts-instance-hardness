"""What the pool, the classical measures and the new measures cost on each dataset.

For every dataset and seed of the main run, the seconds the pool took to produce its out-of-fold
probabilities (``pool_timings.csv``, the sum of its members), the seconds of all the classical
measures together and the seconds of all the TS-IHM and proposed measures together
(``timings.csv``). Per dataset these are reported as mean and standard deviation over seeds.

How to read it: the measures of a run share a distance cache, so a measure is charged only for what
it computes itself, and the matrices the classical measures build first are not charged again to
those that reuse them. A measure that does not depend on the seed is timed once and its time reused
for the other seeds, so the spread over seeds comes from the pool and the seed-dependent measures.
The stand-alone cost of each measure, with nothing shared, is ``study.analysis.timing``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from study.analysis.report import families
from study.settings import ROOT, SEEDS
from tsihm.data import add_dataset_filter, completed

GROUPS = ("pool", "classic", "new")


def seconds_by_group(artifacts: Path, dataset: str, seed: int) -> dict[str, float]:
    """Seconds of the pool, of the classical measures and of the new ones, for one run."""
    folder = artifacts / f"seed={seed}" / dataset
    pool = pd.read_csv(folder / "pool_timings.csv", index_col=0)["seconds"]
    measures = pd.read_csv(folder / "timings.csv", index_col=0)["seconds"]
    group = pd.Series(families(measures.index))
    return {
        "pool": float(pool.sum()),
        "classic": float(measures[group[group == "classic"].index].sum()),
        "new": float(measures[group[group.isin(["raw", "transformed"])].index].sum()),
    }


def cost_table(artifacts: Path, datasets: Sequence[str], seeds: Sequence[int]) -> pd.DataFrame:
    """One row per dataset: mean and standard deviation over seeds of each group's seconds."""
    rows = {}
    for name in datasets:
        runs = pd.DataFrame([seconds_by_group(artifacts, name, seed) for seed in seeds])
        row = {}
        for group in GROUPS:
            row[f"{group}_mean"] = runs[group].mean()
            row[f"{group}_sd"] = runs[group].std()
        rows[name] = row
    return pd.DataFrame(rows).T.rename_axis("dataset")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    args = parser.parse_args(argv)

    datasets = completed(args.artifacts, args.datasets, args.seeds)
    table = cost_table(args.artifacts, datasets, args.seeds)
    table.to_csv(args.artifacts / "cost.csv")
    print(table.round(1).to_string())
    print("\nmedian over datasets of the cost relative to the pool:")
    print(f"  classical measures {(table['classic_mean'] / table['pool_mean']).median():.3f}")
    print(f"  new measures       {(table['new_mean'] / table['pool_mean']).median():.3f}")


if __name__ == "__main__":
    main()

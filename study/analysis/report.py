"""Compares the measures over all datasets, from the correlation tables of an experiment run.

For each reference it reports:

1. the ranking of every measure (mean Spearman rho, worst dataset, wins),
2. the Friedman test with the Nemenyi critical difference, descriptive only,
3. the main inference: each TS-IHM measure against the strongest classical measure, by a paired
   Wilcoxon test over datasets with Holm correction. The comparator is chosen leave-one-out, so
   the baseline does not benefit from being selected on the data it is tested on.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from study.settings import ROOT
from tsihm.evaluation import CorrelationStudy, paired_comparison
from tsihm.evaluation.statistics import leave_one_out_best
from tsihm.measures import default_measures
from tsihm.reference import REFERENCES


def families(columns: Sequence[str]) -> dict[str, str]:
    """``classic`` for the classical measures, the axis name for the TS-IHM ones."""
    axes = {m.name: m.axis for m in default_measures()}
    return {c: ("classic" if axes.get(c) == "classic" else axes[c]) for c in columns if c in axes}


def compare(table: pd.DataFrame) -> dict[str, pd.DataFrame | float]:
    """Summary, rank test and TS-IHM-vs-classic comparison for one table (datasets x measures)."""
    table = table.dropna(axis=1, how="all")
    group = families(table.columns)
    classic = [c for c in table if group.get(c) == "classic"]
    proposed = [c for c in table if group.get(c) in ("raw", "transformed")]

    summary = CorrelationStudy(table).summary()
    summary.insert(0, "family", summary.index.map(group))
    result = {"summary": summary}

    complete = table.dropna(axis=1)
    if len(complete) >= 2 and complete.shape[1] >= 3:
        ranks = CorrelationStudy(complete).ranks()
        result["ranks"] = ranks.average_ranks.rename("average_rank").to_frame()
        result["critical_difference"] = ranks.critical_difference

    if len(table) >= 3 and classic and proposed:
        baseline = table.assign(strongest_classic=leave_one_out_best(table, classic))
        result["vs_classic"] = paired_comparison(
            baseline, proposed, "strongest_classic"
        ).sort_values("mean_diff", ascending=False)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    args = parser.parse_args(argv)

    for reference in REFERENCES:
        path = args.artifacts / f"correlation_{reference}.csv"
        if not path.exists():
            continue
        results = compare(pd.read_csv(path, index_col=0))
        print(f"\n{'=' * 8} reference: {reference} {'=' * 8}")
        print("\nRanking by mean Spearman rho:\n", results["summary"].round(3).to_string())
        if "critical_difference" in results:
            print(f"\nFriedman average ranks (Nemenyi CD = {results['critical_difference']:.2f}):")
            print(results["ranks"].round(2).to_string())
        if "vs_classic" in results:
            print("\nTS-IHM vs strongest classical measure (leave-one-out), Wilcoxon + Holm:")
            print(results["vs_classic"].round(3).to_string())


if __name__ == "__main__":
    main()

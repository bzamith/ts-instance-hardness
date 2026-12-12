"""Are the measures complementary?

Three questions, from the stored measures of the main experiment:

* which measures say the same thing: the correlation between measures, averaged over datasets, and a
  hierarchical clustering of it,
* does combining measures beat the best single one: the average of the within-dataset ranks of the
  best ``k`` measures, of a greedy selection, and a ridge regression on all of them (stacking),
* and is it honest: every combination is chosen or fitted on the other datasets, and judged on the
  one held out, against the best single measure chosen the same way.

Selection and fitting use the first seed's runs of the other datasets; the held-out dataset is
scored on every seed and averaged, as in the main experiment.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

from study.analysis.runs import iter_runs
from study.settings import ROOT, SEEDS
from tsihm.data import add_dataset_filter, completed
from tsihm.evaluation.statistics import paired_comparison
from tsihm.reference import REFERENCES

SIZES = (3, 5, 10)
GREEDY_STEPS = 5
CLUSTER_DISTANCE = 0.3


def unit_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks scaled to [0, 1], column by column; ties share their mean rank."""
    ranks = np.apply_along_axis(rankdata, 0, values)
    return (ranks - 1) / max(len(values) - 1, 1)


def pearson(columns: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Pearson correlation of each column with ``target``; ``NaN`` for a constant column."""
    centred = columns - columns.mean(axis=0)
    target = target - target.mean()
    scale = np.sqrt((centred**2).sum(axis=0) * (target**2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return (centred * target[:, None]).sum(axis=0) / scale


class Runs:
    """Ranks of the measures and of the references, per dataset and seed."""

    def __init__(self, artifacts: Path, datasets: Sequence[str], seeds: Sequence[int]):
        self.seeds = list(seeds)
        raw = {(n, s): (m, r) for n, s, m, r in iter_runs(artifacts, datasets, seeds)}
        if not raw:
            raise ValueError("no finished run to combine")
        complete = set.intersection(*(set(m.columns[m.notna().all()]) for m, _ in raw.values()))
        self.measures = [c for c in next(iter(raw.values()))[0] if c in complete]
        self.datasets = list(datasets)
        self.R = {k: unit_ranks(m[self.measures].to_numpy(float)) for k, (m, _) in raw.items()}
        self.ref = {
            (k, kind): unit_ranks(r[[kind]].to_numpy(float))[:, 0]
            for k, (_, r) in raw.items()
            for kind in REFERENCES
        }

    def score(self, dataset: str, kind: str, combine) -> float:
        """Spearman rho of a combination (a function of the rank matrix), averaged over seeds."""
        rho = [
            pearson(combine(self.R[dataset, s])[:, None], self.ref[(dataset, s), kind])[0]
            for s in self.seeds
        ]
        return float(np.nanmean(rho))

    def training(self, others: Sequence[str], kind: str) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.R[d, s], self.ref[(d, s), kind]) for d in others for s in self.seeds]


def mean_rho(training: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    return np.nanmean([pearson(R, r) for R, r in training], axis=0)


def greedy_selection(training: list[tuple[np.ndarray, np.ndarray]], steps: int) -> list[int]:
    """Measures added one at a time, each the one that most raises the mean rho of the rank average."""
    chosen: list[int] = []
    totals = [np.zeros(len(r)) for _, r in training]
    for _ in range(steps):
        gains = np.nanmean(
            [
                pearson(total[:, None] + R, r)
                for total, (R, r) in zip(totals, training, strict=True)
            ],
            axis=0,
        )
        gains[chosen] = -np.inf
        best = int(np.nanargmax(gains))
        chosen.append(best)
        totals = [total + R[:, best] for total, (R, _) in zip(totals, training, strict=True)]
    return chosen


def held_out_combinations(runs: Runs, kind: str) -> pd.DataFrame:
    """Rho on each dataset, from combinations chosen or fitted on the other datasets."""
    rows = {}
    for dataset in runs.datasets:
        training = runs.training([d for d in runs.datasets if d != dataset], kind)
        per_measure = mean_rho(training)
        order = np.argsort(-np.nan_to_num(per_measure, nan=-np.inf))
        row = {"best_single": runs.score(dataset, kind, lambda R, best=order[0]: R[:, best])}
        for size in SIZES:
            top = order[:size]
            row[f"top_{size}"] = runs.score(
                dataset, kind, lambda R, top=top: R[:, top].mean(axis=1)
            )
        picked = greedy_selection(training, GREEDY_STEPS)
        row[f"greedy_{GREEDY_STEPS}"] = runs.score(
            dataset, kind, lambda R, picked=picked: R[:, picked].mean(axis=1)
        )
        model = Ridge(alpha=10.0).fit(
            np.vstack([R for R, _ in training]), np.concatenate([r for _, r in training])
        )
        row["stacking"] = runs.score(dataset, kind, model.predict)
        rows[dataset] = row
    return pd.DataFrame(rows).T


def measure_clusters(runs: Runs, threshold: float = CLUSTER_DISTANCE) -> pd.DataFrame:
    """Groups of measures that rank the series alike (average linkage on 1 - |mean Spearman|)."""
    first = runs.seeds[0]
    corr = np.nanmean([np.corrcoef(runs.R[d, first], rowvar=False) for d in runs.datasets], axis=0)
    distance = 1 - np.abs(np.nan_to_num(corr))
    np.fill_diagonal(distance, 0)
    labels = fcluster(
        linkage(squareform(distance, checks=False), "average"), threshold, criterion="distance"
    )
    clusters = pd.DataFrame({"cluster": labels}, index=runs.measures)
    clusters["size"] = clusters.groupby("cluster")["cluster"].transform("size")
    return clusters.sort_values(["size", "cluster"], ascending=[False, True])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    args = parser.parse_args(argv)

    out = args.artifacts / "combination"
    out.mkdir(parents=True, exist_ok=True)
    runs = Runs(args.artifacts, completed(args.artifacts, args.datasets, args.seeds), args.seeds)
    clusters = measure_clusters(runs)
    clusters.to_csv(out / "clusters.csv")
    print(
        f"{len(runs.measures)} complete measures in {clusters['cluster'].nunique()} clusters "
        f"(distance {CLUSTER_DISTANCE}); the largest has {clusters['size'].max()}"
    )
    for kind in REFERENCES:
        table = held_out_combinations(runs, kind)
        table.to_csv(out / f"held_out_{kind}.csv")
        versus = paired_comparison(table, [c for c in table if c != "best_single"], "best_single")
        summary = pd.DataFrame({"mean_rho": table.mean()}).join(
            versus[["mean_diff", "wins", "losses", "p_holm"]]
        )
        summary.to_csv(out / f"summary_{kind}.csv")
        print(f"\n{'=' * 8} reference: {kind} {'=' * 8}\n{summary.round(3).to_string()}")


if __name__ == "__main__":
    main()

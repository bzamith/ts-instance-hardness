"""Do the conclusions hold at the top of the ranking, where hardness is used?

Spearman weighs the whole ranking alike, but the hardest few series are the ones removed, relabelled
or inspected. For each measure and reference this reports, per dataset (averaged over seeds):

* Kendall's tau-b, the other whole-ranking agreement,
* precision@k: the share of the measure's ``k`` hardest series that are among the reference's ``k``
  hardest, for the hardest 5% and 10%, with ties broken at random in expectation,
* NDCG@10%: the reference hardness gathered by the measure's top 10%, against the best possible.

Each table then goes through the same comparison as the main report.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from study.analysis.report import compare
from study.analysis.runs import iter_runs, mean_over_seeds, top_set
from study.settings import ROOT, SEEDS
from tsihm.data import add_dataset_filter, completed
from tsihm.reference import REFERENCES

FRACTIONS = {"precision_5": 0.05, "precision_10": 0.10}
NDCG_FRACTION = 0.10
METRICS = ("tau", *FRACTIONS, "ndcg_10")


def precision_at(score: np.ndarray, reference: np.ndarray, fraction: float) -> float:
    k = max(1, round(fraction * len(score)))
    return float(top_set(score, k) @ top_set(reference, k) / k)


def ndcg_at(score: np.ndarray, reference: np.ndarray, fraction: float) -> float:
    """NDCG of the top ``fraction`` by ``score``, the gain of a series being its reference hardness.

    A group of series with equal scores shares its mean gain: their order is arbitrary.
    """
    k = max(1, round(fraction * len(score)))
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    order = np.argsort(-score, kind="stable")
    gains = np.asarray(reference, dtype=float)[order]
    sorted_scores = score[order]
    start = 0
    while start < k:
        stop = start + 1
        while stop < len(score) and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        gains[start:stop] = gains[start:stop].mean()
        start = stop
    ideal = np.sort(reference)[::-1][:k]
    best = ideal @ discount
    return float(gains[:k] @ discount / best) if best > 0 else np.nan


def run_metrics(measures: pd.DataFrame, reference: np.ndarray) -> dict[str, pd.Series]:
    """Every metric of every measure against one reference, on one dataset and seed."""
    rows: dict[str, dict[str, float]] = {metric: {} for metric in METRICS}
    for name in measures:
        score = measures[name].to_numpy(float)
        if np.isnan(score).any() or np.ptp(score) == 0 or np.ptp(reference) == 0:
            for metric in METRICS:
                rows[metric][name] = np.nan
            continue
        rows["tau"][name] = float(kendalltau(score, reference).statistic)
        for metric, fraction in FRACTIONS.items():
            rows[metric][name] = precision_at(score, reference, fraction)
        rows["ndcg_10"][name] = ndcg_at(score, reference, NDCG_FRACTION)
    return {metric: pd.Series(values) for metric, values in rows.items()}


def rank_metric_tables(
    artifacts: Path, datasets: Sequence[str], seeds: Sequence[int]
) -> dict[tuple[str, str], pd.DataFrame]:
    """``(metric, reference) -> table`` (rows: datasets, columns: measures), averaged over seeds."""
    gathered: dict[tuple[str, str], dict[str, list[pd.Series]]] = {}
    for name, _, measures, references in iter_runs(artifacts, datasets, seeds):
        for kind in REFERENCES:
            for metric, values in run_metrics(measures, references[kind].to_numpy(float)).items():
                gathered.setdefault((metric, kind), {}).setdefault(name, []).append(values)
    return {
        key: pd.DataFrame(
            {name: mean_over_seeds(per_seed) for name, per_seed in by_dataset.items()}
        ).T
        for key, by_dataset in gathered.items()
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    args = parser.parse_args(argv)

    datasets = completed(args.artifacts, args.datasets, args.seeds)
    for (metric, kind), table in rank_metric_tables(args.artifacts, datasets, args.seeds).items():
        table.to_csv(args.artifacts / f"rank_metrics_{metric}_{kind}.csv")
        results = compare(table)
        print(f"\n{'=' * 8} {metric}, reference: {kind} {'=' * 8}")
        print(results["summary"].head(8).round(3).to_string())
        if "vs_classic" in results:
            print("\nbest against the strongest classical measure (Wilcoxon + Holm):")
            print(results["vs_classic"].head(5).round(3).to_string())


if __name__ == "__main__":
    main()

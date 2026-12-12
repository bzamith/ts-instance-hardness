"""Reading back what the main experiment stored, one dataset and seed at a time."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from study.analysis.report import families
from study.settings import ROOT, SEEDS
from tsihm.data import add_dataset_filter
from tsihm.evaluation import CorrelationStudy, spearman_against_reference
from tsihm.reference import REFERENCES


def analysis_parser(doc: str | None) -> argparse.ArgumentParser:
    """The command line every analysis shares: where the artifacts are, the seeds, which datasets."""
    parser = argparse.ArgumentParser(description=(doc or "").strip().splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    return parser


def not_larger_than(artifacts: Path, datasets: Sequence[str], seed: int, cap: int) -> list[str]:
    """The datasets of at most ``cap`` series; the others are named on screen and left out."""
    sizes = {
        n: len(pd.read_csv(artifacts / f"seed={seed}" / n / "references.csv")) for n in datasets
    }
    left_out = [name for name, size in sizes.items() if size > cap]
    if left_out:
        print(f"left out ({cap} series at most): {', '.join(left_out)}")
    return [name for name in datasets if name not in left_out]


def read_run(artifacts: Path, dataset: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(measures, references)`` of one dataset and seed: one row per series."""
    folder = artifacts / f"seed={seed}" / dataset
    return pd.read_csv(folder / "measures.csv"), pd.read_csv(folder / "references.csv")


def iter_runs(
    artifacts: Path, datasets: Sequence[str], seeds: Sequence[int]
) -> Iterator[tuple[str, int, pd.DataFrame, pd.DataFrame]]:
    for name in datasets:
        for seed in seeds:
            measures, references = read_run(artifacts, name, seed)
            yield name, seed, measures, references


def correlation_tables(artifacts: Path) -> dict[str, pd.DataFrame]:
    """The per-dataset Spearman tables of the main experiment, one per reference."""
    return {
        kind: pd.read_csv(artifacts / f"correlation_{kind}.csv", index_col=0)
        for kind in REFERENCES
        if (artifacts / f"correlation_{kind}.csv").exists()
    }


def summarise_table(table: pd.DataFrame) -> pd.DataFrame:
    """Mean, spread, worst and wins of a table of per-dataset scores, with the measure's family."""
    summary = CorrelationStudy(table.dropna(axis=1, how="all")).summary()
    summary.insert(0, "family", summary.index.map(families(summary.index)))
    return summary


def mean_over_seeds(per_seed: Sequence[pd.Series]) -> pd.Series:
    return pd.concat(per_seed, axis=1).mean(axis=1)


def top_set(score: np.ndarray, k: int) -> np.ndarray:
    """Probability that each series is in the top ``k`` when ties are broken at random.

    A coarse score (kDN takes a handful of values, the error reference nine) cannot say which of
    the tied series come first; breaking ties by position would reward whichever order the file has.
    """
    score = np.asarray(score, dtype=float)
    order = np.sort(score)[::-1]
    threshold = order[k - 1]
    above = score > threshold
    tied = score == threshold
    inclusion = above.astype(float)
    inclusion[tied] = (k - above.sum()) / tied.sum()
    return inclusion


def rho_by_variant(
    artifacts: Path,
    folder: Path,
    datasets: Sequence[str],
    seeds: Sequence[int],
    scorer: Callable[[np.ndarray, np.ndarray], pd.DataFrame],
    load: Callable[[str], tuple[np.ndarray, np.ndarray]],
) -> dict[str, pd.DataFrame]:
    """Spearman rho of variants of a measure, per reference (rows: datasets, columns: variants).

    ``scorer(X, y)`` gives one column per variant. Its output is kept in ``folder`` for each dataset,
    so an interrupted run resumes; the variants must not depend on the seed, so their scores are
    correlated with the references of every seed and averaged, as in the main experiment.
    """
    rows: dict[str, dict[str, pd.Series]] = {kind: {} for kind in REFERENCES}
    for name in datasets:
        path = folder / f"{name}.csv"
        if path.exists():
            scores = pd.read_csv(path)
        else:
            scores = scorer(*load(name))
            folder.mkdir(parents=True, exist_ok=True)
            scores.to_csv(path, index=False)
        for kind in REFERENCES:
            rows[kind][name] = mean_over_seeds(
                [
                    spearman_against_reference(
                        scores, pd.read_csv(artifacts / f"seed={s}" / name / "references.csv")[kind]
                    )
                    for s in seeds
                ]
            )
    return {kind: pd.DataFrame(by_dataset).T for kind, by_dataset in rows.items()}

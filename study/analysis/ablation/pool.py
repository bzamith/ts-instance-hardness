"""Does the advantage of a measure come from the members of the pool?

A measure that is built on DTW or on ROCKET neighbourhoods is scored against a reference that is
built from, among others, a kNN-DTW and a ROCKET classifier. If it wins because it resembles
those members, the reference without them should favour it less. This module rebuilds the
references from the stored out-of-fold probabilities with members left out, and scores the stored
measures against each of them. Nothing is trained.

Ablations: the full pool, each member left out (one member per family of the taxonomy, so this is
also leaving a family out), the two members closest to the winning measures left out together
(``-knn_dtw-rocket``), and every other pair left out, whose average is the control for removing two
members at random.
"""

from __future__ import annotations

import argparse
import itertools
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from study.analysis.report import compare
from study.progress import Progress
from study.settings import ROOT, SEEDS
from tsihm.data import DATASETS, add_dataset_filter, completed, load_ucr
from tsihm.evaluation import spearman_against_reference
from tsihm.pool import OutOfFoldProbabilities
from tsihm.reference import REFERENCES, reference_hardness

FOCAL = ("mTLSC", "Consensus_LSC", "mTKDN", "TKDN", "Hybrid_N2", "kDN_ROCKET", "RidgeLOO")
CLOSEST_TO_THE_WINNERS = ("knn_dtw", "rocket")
PAIR_CONTROL = "-pair (mean)"


def ablations(members: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Name -> members left out: the full pool, each single member, and every pair."""
    found = {"full": ()}
    found |= {f"-{m}": (m,) for m in members}
    found |= {"-" + "-".join(pair): pair for pair in itertools.combinations(members, 2)}
    return found


def restricted(
    predictions: OutOfFoldProbabilities, left_out: Sequence[str]
) -> OutOfFoldProbabilities:
    """The same predictions without the named members."""
    keep = [j for j, name in enumerate(predictions.model_names) if name not in left_out]
    return OutOfFoldProbabilities(
        predictions.values[keep],
        [predictions.model_names[j] for j in keep],
        predictions.classes,
        predictions.n_folds,
    )


def load_predictions(path: Path) -> OutOfFoldProbabilities:
    stored = np.load(path, allow_pickle=False)
    return OutOfFoldProbabilities(
        stored["values"],
        [str(name) for name in stored["model_names"]],
        stored["classes"],
        int(stored["n_folds"]),
    )


def ablation_rho(
    artifacts: Path,
    datasets: Sequence[str] = DATASETS,
    seeds: Sequence[int] = SEEDS,
    labels: Callable[[str], np.ndarray] = lambda name: load_ucr(name).y,
) -> tuple[dict[str, dict[str, pd.DataFrame]], pd.DataFrame]:
    """Spearman rho per ablation and reference, and how much each ablated reference moves.

    Returns ``({reference: {ablation: datasets x measures}}, agreement)``, rho averaged over seeds,
    and ``agreement``: the Spearman correlation between the ablated and the full reference of each
    dataset (rows: ablation, columns: reference), averaged over datasets and seeds.
    """
    rho: dict[str, dict[str, list[pd.DataFrame]]] = {r: {} for r in REFERENCES}
    moved: dict[tuple[str, str], list[float]] = {}
    progress = Progress(len(datasets) * len(seeds), "pool ablation")
    for name in datasets:
        y = labels(name)
        for seed in seeds:
            folder = artifacts / f"seed={seed}" / name
            predictions = load_predictions(folder / "oof_probabilities.npz")
            measures = pd.read_csv(folder / "measures.csv")
            full = reference_hardness(y, predictions)
            for label, left_out in ablations(predictions.model_names).items():
                reference = reference_hardness(y, restricted(predictions, left_out))
                for kind, values in reference.items():
                    scores = spearman_against_reference(measures, values).rename(name)
                    rho[kind].setdefault(label, []).append(scores.to_frame().T)
                    moved.setdefault((label, kind), []).append(
                        float(spearmanr(values, full[kind]).statistic)
                    )
            progress.step(f"{name} seed {seed}")
    tables = {
        kind: {
            label: pd.concat(parts).groupby(level=0).mean().reindex(datasets)
            for label, parts in by_label.items()
        }
        for kind, by_label in rho.items()
    }
    agreement = pd.DataFrame(
        {
            kind: {label: np.nanmean(v) for (label, k), v in moved.items() if k == kind}
            for kind in REFERENCES
        }
    )
    return tables, agreement


def summarise(tables: dict[str, pd.DataFrame], focal: Sequence[str] = FOCAL) -> pd.DataFrame:
    """Per ablation: mean rho of the focal measures and of the best classical one, and the gap.

    ``gap_mTLSC`` and ``p_holm_mTLSC`` come from the paired test of the report (against the
    strongest classical measure chosen leave-one-out).
    """
    rows = {}
    for label, table in tables.items():
        result = compare(table)
        summary = result["summary"]
        classic = summary[summary["family"] == "classic"]["mean_rho"]
        row = {m: summary["mean_rho"].get(m, np.nan) for m in focal}
        row["best_classic"] = classic.max()
        row["best_classic_name"] = classic.idxmax()
        versus = result.get("vs_classic")
        if versus is not None and "mTLSC" in versus.index:
            row["gap_mTLSC"] = versus.loc["mTLSC", "mean_diff"]
            row["p_holm_mTLSC"] = versus.loc["mTLSC", "p_holm"]
        rows[label] = row
    return pd.DataFrame(rows).T


def condensed(summary: pd.DataFrame, singles: Sequence[str]) -> pd.DataFrame:
    """The full pool, each single member left out, the closest pair and the mean of the other pairs."""
    closest = "-" + "-".join(CLOSEST_TO_THE_WINNERS)
    others = [name for name in summary.index if name.count("-") == 2 and name != closest]
    control = summary.drop(columns="best_classic_name").loc[others].astype(float).mean()
    keep = ["full", *[f"-{m}" for m in singles], closest]
    return pd.concat([summary.loc[keep], control.rename(PAIR_CONTROL).to_frame().T])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    args = parser.parse_args(argv)

    datasets = completed(args.artifacts, args.datasets, args.seeds)
    tables, agreement = ablation_rho(args.artifacts, datasets, args.seeds)
    agreement.round(3).to_csv(args.artifacts / "ablation_reference_agreement.csv")
    print("\nSpearman between the ablated reference and the full one (mean over datasets, seeds):")
    print(
        agreement.loc[
            [
                i
                for i in agreement.index
                if i.count("-") <= 1 or i == f"-{'-'.join(CLOSEST_TO_THE_WINNERS)}"
            ]
        ]
        .round(3)
        .to_string()
    )
    members = [m for m in next(iter(tables.values())) if m.startswith("-") and m.count("-") == 1]
    singles = [m[1:] for m in members]
    for kind, by_label in tables.items():
        summary = summarise(by_label)
        summary.to_csv(args.artifacts / f"ablation_summary_{kind}.csv")
        pd.concat({label: t.mean() for label, t in by_label.items()}, axis=1).to_csv(
            args.artifacts / f"ablation_rho_{kind}.csv"
        )
        print(f"\n{'=' * 8} reference: {kind} {'=' * 8}")
        print(condensed(summary, singles).round(3).to_string())


if __name__ == "__main__":
    main()

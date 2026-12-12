"""For which data does the gain appear?

The gain of the best proposed measure over the strongest classical one (both read from the main
experiment, see :mod:`study.analysis.focus`) is taken per dataset and set against what is known of
the dataset: number of series, length, number of classes, class imbalance, and the accuracy of the
pool. Two views: the rank correlation of the gain with each characteristic, and how well a ridge
regression on all of them predicts the gain of a dataset it has not seen (leave-one-dataset-out).
With a few dozen datasets this is descriptive, and the characteristics are correlated with each other.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from study.analysis.focus import best_proposed, gain_over_classic, strongest_classic
from study.analysis.runs import correlation_tables
from study.settings import ROOT, SEEDS
from tsihm.data import add_dataset_filter, completed, load_ucr

FEATURES = ("log_series", "length", "classes", "imbalance", "pool_accuracy")


def characteristics(
    artifacts: Path,
    datasets: Sequence[str],
    seeds: Sequence[int],
    load: Callable[[str], tuple[np.ndarray, np.ndarray]] | None = None,
) -> pd.DataFrame:
    """Size, length, classes, imbalance (largest class over smallest) and mean pool accuracy."""
    load = load or (lambda name: (lambda d: (d.X, d.y))(load_ucr(name)))
    rows = {}
    for name in datasets:
        X, y = load(name)
        counts = np.bincount(np.unique(y, return_inverse=True)[1])
        accuracy = np.mean(
            [
                pd.read_csv(artifacts / f"seed={s}" / name / "pool_scores.csv")["accuracy"].mean()
                for s in seeds
            ]
        )
        rows[name] = {
            "log_series": np.log10(len(y)),
            "length": X.shape[1],
            "classes": len(counts),
            "imbalance": counts.max() / counts.min(),
            "pool_accuracy": accuracy,
        }
    return pd.DataFrame(rows).T[list(FEATURES)]


def association(gain: pd.Series, features: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of the gain with each characteristic."""
    rows = {}
    for column in features:
        result = spearmanr(features[column], gain, nan_policy="omit")
        rows[column] = {"rho": result.statistic, "p": result.pvalue}
    return pd.DataFrame(rows).T


def leave_one_dataset_out(
    gain: pd.Series, features: pd.DataFrame, alpha: float = 1.0
) -> dict[str, float]:
    """Ridge regression of the gain on the characteristics, each dataset predicted without itself.

    ``r2`` is against predicting the mean of the other datasets, so zero is no better than knowing
    nothing about the dataset and a negative value is worse.
    """
    usable = gain.notna()
    X, y = features[usable].to_numpy(float), gain[usable].to_numpy(float)
    predicted = np.empty_like(y)
    for held_out in range(len(y)):
        keep = np.arange(len(y)) != held_out
        scaler = StandardScaler().fit(X[keep])
        model = Ridge(alpha=alpha).fit(scaler.transform(X[keep]), y[keep])
        predicted[held_out] = model.predict(scaler.transform(X[[held_out]]))[0]
    baseline = np.array([y[np.arange(len(y)) != i].mean() for i in range(len(y))])
    residual = ((y - predicted) ** 2).sum()
    return {
        "datasets": int(len(y)),
        "r2": float(1 - residual / ((y - baseline) ** 2).sum()),
        "rho": float(spearmanr(predicted, y).statistic),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    args = parser.parse_args(argv)

    out = args.artifacts / "meta"
    out.mkdir(parents=True, exist_ok=True)
    tables = correlation_tables(args.artifacts)
    datasets = [
        n
        for n in completed(args.artifacts, args.datasets, args.seeds)
        if n in next(iter(tables.values())).index
    ]
    features = characteristics(args.artifacts, datasets, args.seeds)
    for kind, table in tables.items():
        table = table.loc[datasets]
        best, classic = best_proposed(table), strongest_classic(table)
        gain = gain_over_classic(table, best)
        features.assign(gain=gain).to_csv(out / f"gain_{kind}.csv")
        association(gain, features).to_csv(out / f"association_{kind}.csv")
        loo = leave_one_dataset_out(gain, features)
        pd.Series(loo).to_csv(out / f"leave_one_out_{kind}.csv", header=False)
        print(f"\n{'=' * 8} reference: {kind} {'=' * 8}")
        print(f"best proposed: {best}; strongest classical on the whole table: {classic}")
        print(
            f"mean gain {gain.mean():.3f}, positive on {(gain > 0).sum()} of {gain.notna().sum()} datasets"
        )
        print(association(gain, features).round(3).to_string())
        print(f"predicting the gain of an unseen dataset: R2 {loo['r2']:.2f}, rho {loo['rho']:.2f}")


if __name__ == "__main__":
    main()

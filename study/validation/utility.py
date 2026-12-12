"""Do the measures serve a purpose? Pruning the hardest training series and testing the classifier.

On the original train/test split of each dataset, the hardest 5, 10 and 20% of the training series
are removed, a classifier is trained on the rest and its accuracy on the untouched test set is
compared with training on everything. The hardness comes from a measure computed on the training set
alone, so nothing of the test set is used. Each selector is set against the same fraction removed at
random and against the pool's hardness, taken from a three-member pool run on the training set alone
(the full pool of the main experiment has seen the test labels in its folds, which would leak).

The measures are, by default, the best proposed and the strongest classical one of the main
experiment (see :mod:`study.analysis.focus`); ``--measures`` names others. With ``--noise`` the training labels are first flipped at those rates (the test labels never are):
pruning is expected to pay on noisy labels and to cost a little on clean ones, and both are reported.
A classifier never loses a class: a series is kept when removing it would leave its class with fewer than ``MIN_PER_CLASS``.

A measure scores only the series it is given, with their labels, so it has no value for a new series:
whether hardness computed on training predicts the errors on test cannot be asked of these measures.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from aeon.classification.convolution_based import RocketClassifier
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
from aeon.classification.interval_based import TimeSeriesForestClassifier
from sklearn.base import BaseEstimator, clone

from study.analysis.focus import PRIMARY, best_proposed, strongest_classic
from study.analysis.runs import correlation_tables
from study.progress import Progress, configure_logging
from study.settings import ROOT, SEEDS
from study.validation.label_noise import flip_labels
from tsihm.data import add_dataset_filter, completed, load_ucr
from tsihm.evaluation.statistics import paired_comparison
from tsihm.measures import HardnessEvaluator, default_measures
from tsihm.pool import cross_val_pool_probabilities
from tsihm.pool.classifiers import fast_pool
from tsihm.reference import reference_hardness

logger = logging.getLogger(__name__)

FRACTIONS = (0.05, 0.10, 0.20)
MIN_PER_CLASS = 2
BASELINE = "none"
RANDOM = "random"
POOL = "pool"

Classifiers = Mapping[str, Callable[[int], BaseEstimator]]


def default_classifiers() -> Classifiers:
    return {
        "knn_dtw": lambda seed: KNeighborsTimeSeriesClassifier(distance="dtw", n_neighbors=1),
        "rocket": lambda seed: RocketClassifier(n_kernels=2000, random_state=seed),
        "tsf": lambda seed: TimeSeriesForestClassifier(random_state=seed),
    }


def pruned_indices(hardness: np.ndarray, y: np.ndarray, fraction: float) -> np.ndarray:
    """Indices that remain after removing the hardest ``fraction``, keeping every class alive.

    Ties are broken by position, which is arbitrary but the same for every selector.
    """
    remaining = {c: int((y == c).sum()) for c in np.unique(y)}
    keep = np.ones(len(y), dtype=bool)
    to_remove = round(fraction * len(y))
    for index in np.argsort(-hardness, kind="stable"):
        if to_remove == 0:
            break
        if remaining[y[index]] <= MIN_PER_CLASS:
            continue
        keep[index] = False
        remaining[y[index]] -= 1
        to_remove -= 1
    return np.flatnonzero(keep)


def selectors(
    X: np.ndarray, y: np.ndarray, seed: int, measures: Sequence[str]
) -> dict[str, np.ndarray]:
    """Hardness of every training series under each selector (higher is removed first)."""
    chosen = [m for m in default_measures(seed) if m.name in measures]
    if len(chosen) != len(measures):
        missing = set(measures) - {m.name for m in chosen}
        raise ValueError(f"unknown measures: {sorted(missing)}")
    scores = HardnessEvaluator(chosen).compute(X, y)
    pool = cross_val_pool_probabilities(X, y, fast_pool(seed), random_state=seed)
    return {
        **{name: scores[name].to_numpy(float) for name in scores},
        POOL: reference_hardness(y, pool)["probability"],
        RANDOM: np.random.default_rng(seed).uniform(size=len(y)),
    }


def prune_and_score(
    train: tuple[np.ndarray, np.ndarray],
    test: tuple[np.ndarray, np.ndarray],
    hardness: Mapping[str, np.ndarray],
    classifiers: Classifiers,
    seed: int,
    fractions: Sequence[float] = FRACTIONS,
) -> pd.DataFrame:
    """Test accuracy of each classifier trained on what each selector leaves, long format."""
    (X, y), (X_test, y_test) = train, test
    rows = []
    plans = [(BASELINE, 0.0, np.arange(len(y)))] + [
        (name, fraction, pruned_indices(scores, y, fraction))
        for name, scores in hardness.items()
        for fraction in fractions
    ]
    for selector, fraction, keep in plans:
        for classifier, make in classifiers.items():
            model = clone(make(seed)) if hasattr(make(seed), "get_params") else make(seed)
            accuracy = float((model.fit(X[keep], y[keep]).predict(X_test) == y_test).mean())
            rows.append((selector, fraction, classifier, accuracy))
    return pd.DataFrame(rows, columns=["selector", "fraction", "classifier", "accuracy"])


def accuracy_changes(runs: pd.DataFrame) -> pd.DataFrame:
    """Test accuracy minus that of training on everything, per dataset, seed-averaged."""
    keys = ["dataset", "seed", "noise", "classifier"]
    base = runs[runs["selector"] == BASELINE].set_index(keys)["accuracy"]
    pruned = runs[runs["selector"] != BASELINE].copy()
    index = pd.MultiIndex.from_frame(pruned[keys])
    pruned["change"] = pruned["accuracy"].to_numpy() - base.reindex(index).to_numpy()
    return (
        pruned.groupby(["noise", "classifier", "fraction", "selector", "dataset"])["change"]
        .mean()
        .reset_index()
    )


def summarise(changes: pd.DataFrame) -> pd.DataFrame:
    """Per noise rate, classifier and fraction: mean change of each selector, and against random pruning."""
    rows = []
    for (noise, classifier, fraction), block in changes.groupby(
        ["noise", "classifier", "fraction"]
    ):
        table = block.pivot(index="dataset", columns="selector", values="change")
        challengers = [c for c in table if c != RANDOM]
        versus = paired_comparison(table, challengers, RANDOM)
        for selector in table:
            rows.append(
                {
                    "noise": noise,
                    "classifier": classifier,
                    "fraction": fraction,
                    "selector": selector,
                    "mean_change": table[selector].mean(),
                    "vs_random": table[selector].mean() - table[RANDOM].mean(),
                    "p_holm": versus["p_holm"].get(selector, np.nan),
                }
            )
    return pd.DataFrame(rows)


def run_dataset(
    name: str,
    train: tuple[np.ndarray, np.ndarray],
    test: tuple[np.ndarray, np.ndarray],
    folder: Path,
    seed: int,
    measures: Sequence[str],
    classifiers: Classifiers,
    noise: float = 0.0,
) -> pd.DataFrame:
    path = folder / f"seed={seed}" / f"{name}_noise={noise}.csv"
    if path.exists():
        return pd.read_csv(path)
    X, y = train
    if noise:
        y = flip_labels(y, noise, np.random.default_rng([seed, int(noise * 1000), 7]))[0]
    result = prune_and_score((X, y), test, selectors(X, y, seed, measures), classifiers, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=ROOT, help="the artifacts of the main experiment"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument(
        "--measures", nargs="+", default=None, help="default: best proposed and strongest classical"
    )
    parser.add_argument(
        "--max-instances", type=int, default=1000, help="larger training sets are left out"
    )
    add_dataset_filter(parser)
    args = parser.parse_args(argv)
    configure_logging()

    measures = args.measures
    if measures is None:
        table = correlation_tables(args.out)[PRIMARY]
        measures = [best_proposed(table), strongest_classic(table)]
    print(
        f"selectors: {', '.join(measures)}, {POOL} (three-member pool on the training set), {RANDOM}"
    )
    folder = args.out / "utility"
    classifiers = default_classifiers()
    frames = []
    names = completed(args.out, args.datasets, args.seeds)
    progress = Progress(len(names) * len(args.seeds) * len(args.noise), "utility")
    for name in names:
        train, test = (
            (lambda d: (d.X, d.y))(load_ucr(name, split=part)) for part in ("train", "test")
        )
        if len(train[1]) > args.max_instances:
            print(f"left out: {name} ({len(train[1])} training series)")
            progress.skip(f"{name} left out", len(args.seeds) * len(args.noise))
            continue
        for seed, noise in product(args.seeds, args.noise):
            logger.info("utility: %s, seed %d, noise %s", name, seed, noise)
            result = run_dataset(name, train, test, folder, seed, measures, classifiers, noise)
            frames.append(result.assign(dataset=name, seed=seed, noise=noise))
            progress.step(f"{name} seed {seed} noise {noise}")
    if not frames:
        raise SystemExit("no finished dataset to run on")
    runs = pd.concat(frames, ignore_index=True)
    runs.to_csv(folder / "runs.csv", index=False)
    summary = summarise(accuracy_changes(runs))
    summary.to_csv(folder / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

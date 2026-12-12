"""Ground truth that does not come from the pool: labels flipped at known positions.

The pool defines hardness by how its members fail, so a measure that agrees with it is only as
good as the pool. A flipped label is a series that is wrong by construction, whatever any model
does. On each real dataset a share of the labels (5, 10 and 20%) is changed to another class at
random, the measures are computed again on the noisy labels, and each is scored on how well it
ranks the flipped series first: the AUC and the precision at the number of flipped series.

Two baselines are free: the pool's hardness, taken from the stored out-of-fold probabilities
(members trained on the clean labels, scored against the noisy ones), and the same AUC restricted to
the series that were already hard before the flip, which asks whether a measure can tell a wrong
label from a hard boundary. The pool is not run again; the measures are, per rate and seed.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from study.analysis.runs import summarise_table, top_set
from study.progress import Progress, configure_logging
from study.settings import ROOT, SEEDS
from study.validation.localisation import detection_auc
from tsihm.data import add_dataset_filter, completed, load_ucr
from tsihm.measures import HardnessEvaluator, default_measures
from tsihm.measures.base import BaseTSMeasure
from tsihm.pool import OutOfFoldProbabilities
from tsihm.reference import reference_hardness

logger = logging.getLogger(__name__)

RATES = (0.05, 0.10, 0.20)
#: Series that were already hard: the top quartile of the pool's hardness on the clean labels.
HARD_QUANTILE = 0.75


def flip_labels(
    y: np.ndarray, rate: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """``(noisy labels, flipped mask)``: ``rate`` of the series get a different class, at random.

    A class keeps at least one series, so no class disappears from the data.
    """
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("needs at least two classes")
    noisy = y.copy()
    flipped = np.zeros(len(y), dtype=bool)
    counts = {c: int((y == c).sum()) for c in classes}
    for index in rng.permutation(len(y))[: round(rate * len(y))]:
        if counts[y[index]] <= 1:
            continue
        noisy[index] = rng.choice(classes[classes != y[index]])
        counts[y[index]] -= 1
        flipped[index] = True
    return noisy, flipped


def detection_scores(
    scores: pd.DataFrame, flipped: np.ndarray, clean_hardness: np.ndarray
) -> dict[str, pd.Series]:
    """Per measure: AUC for flagging the flipped series, precision at k, AUC among already-hard series."""
    k = int(flipped.sum())
    hard = clean_hardness >= np.quantile(clean_hardness, HARD_QUANTILE)
    auc, precision, auc_hard = {}, {}, {}
    for name in scores:
        column = scores[name].to_numpy(float)
        usable = not np.isnan(column).any()
        auc[name] = detection_auc(column, flipped) if usable else np.nan
        precision[name] = float(top_set(column, k)[flipped].sum() / k) if usable and k else np.nan
        auc_hard[name] = detection_auc(column[hard], flipped[hard]) if usable else np.nan
    return {
        "auc": pd.Series(auc),
        "precision": pd.Series(precision),
        "auc_hard": pd.Series(auc_hard),
    }


def pool_baselines(predictions: OutOfFoldProbabilities, noisy: np.ndarray) -> pd.DataFrame:
    """The pool's hardness read against the noisy labels, as two more columns to rank."""
    return pd.DataFrame(reference_hardness(noisy, predictions)).add_prefix("pool_")


def stored_predictions(folder: Path) -> OutOfFoldProbabilities:
    stored = np.load(folder / "oof_probabilities.npz", allow_pickle=False)
    return OutOfFoldProbabilities(
        stored["values"],
        [str(name) for name in stored["model_names"]],
        stored["classes"],
        int(stored["n_folds"]),
    )


def run_dataset(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    artifacts: Path,
    seed: int,
    rates: Sequence[float] = RATES,
    measures: Callable[[int], Sequence[BaseTSMeasure]] = default_measures,
) -> dict[tuple[str, float], pd.Series]:
    """Detection scores of every measure at every rate, for one dataset and seed.

    The noisy measures are kept in ``label_noise/seed=<s>/<dataset>/rate=<r>.csv``, so an
    interrupted run resumes.
    """
    run = artifacts / f"seed={seed}" / name
    folder = artifacts / "label_noise" / f"seed={seed}" / name
    folder.mkdir(parents=True, exist_ok=True)
    predictions = stored_predictions(run)
    clean = reference_hardness(y, predictions)["probability"]
    results: dict[tuple[str, float], pd.Series] = {}
    realized = []
    for rate in rates:
        noisy, flipped = flip_labels(y, rate, np.random.default_rng([seed, int(rate * 1000)]))
        realized.append((rate, float(flipped.mean())))
        path = folder / f"rate={rate}.csv"
        if path.exists():
            computed = pd.read_csv(path)
        else:
            computed = HardnessEvaluator(list(measures(seed)), on_error="nan").compute(X, noisy)
            computed.to_csv(path, index=False)
        scores = pd.concat([computed, pool_baselines(predictions, noisy)], axis=1)
        for metric, values in detection_scores(scores, flipped, clean).items():
            results[metric, rate] = values
    pd.DataFrame(realized, columns=["requested", "realized"]).to_csv(
        folder / "realized.csv", index=False
    )
    return results


def realized_rates(artifacts: Path) -> pd.DataFrame:
    """Share of labels actually flipped per requested rate: it falls short when a class has too few series."""
    frames = [pd.read_csv(p) for p in (artifacts / "label_noise").glob("seed=*/*/realized.csv")]
    if not frames:
        return pd.DataFrame(columns=["requested", "mean", "min"])
    return pd.concat(frames).groupby("requested")["realized"].agg(["mean", "min"]).reset_index()


def run(
    artifacts: Path,
    datasets: Sequence[str],
    seeds: Sequence[int],
    rates: Sequence[float] = RATES,
    load: Callable[[str], tuple[np.ndarray, np.ndarray]] | None = None,
    measures: Callable[[int], Sequence[BaseTSMeasure]] = default_measures,
) -> dict[tuple[str, float], pd.DataFrame]:
    """``(metric, rate) -> table`` (rows: datasets, columns: measures), averaged over seeds."""
    load = load or (lambda name: (lambda d: (d.X, d.y))(load_ucr(name)))
    gathered: dict[tuple[str, float], dict[str, list[pd.Series]]] = {}
    progress = Progress(len(datasets) * len(seeds), "label noise")
    for name in datasets:
        X, y = load(name)
        for seed in seeds:
            logger.info("label noise: %s, seed %d", name, seed)
            for key, values in run_dataset(name, X, y, artifacts, seed, rates, measures).items():
                gathered.setdefault(key, {}).setdefault(name, []).append(values)
            progress.step(f"{name} seed {seed}")
    return {
        key: pd.DataFrame(
            {
                name: pd.concat(per_seed, axis=1).mean(axis=1)
                for name, per_seed in by_dataset.items()
            }
        ).T
        for key, by_dataset in gathered.items()
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=ROOT, help="the artifacts of the main experiment"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--rates", nargs="+", type=float, default=list(RATES))
    parser.add_argument(
        "--max-instances",
        type=int,
        default=500,
        help="larger datasets are left out (measures per rate)",
    )
    add_dataset_filter(parser)
    args = parser.parse_args(argv)
    configure_logging()

    datasets = completed(args.out, args.datasets, args.seeds)
    sizes = {
        n: len(pd.read_csv(args.out / f"seed={args.seeds[0]}" / n / "references.csv"))
        for n in datasets
    }
    left_out = [n for n, size in sizes.items() if size > args.max_instances]
    if left_out:
        print(f"left out ({args.max_instances} series at most): {', '.join(left_out)}")
    datasets = [n for n in datasets if n not in left_out]
    for (metric, rate), table in run(args.out, datasets, args.seeds, args.rates).items():
        table.to_csv(args.out / "label_noise" / f"{metric}_rate={rate}.csv")
        print(f"\n{'=' * 8} {metric}, {rate:.0%} of the labels flipped {'=' * 8}")
        print(summarise_table(table).head(10).round(3).to_string())
    rates = realized_rates(args.out)
    rates.to_csv(args.out / "label_noise" / "realized_rates.csv", index=False)
    print(f"\nrates actually flipped:\n{rates.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()

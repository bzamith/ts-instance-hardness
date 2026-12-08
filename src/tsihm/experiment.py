"""The experimental protocol: pool -> reference -> measures -> correlation, per dataset and seed.

Artifacts of one run are written to ``<out>/seed=<seed>/<dataset>/``:

* ``oof_probabilities.npz``: the pool's out-of-fold probabilities (the expensive step), with a
  signature of the pool: predictions made by a different pool are recomputed,
* ``pool_timings.csv``: seconds each pool member took (when the pool was run with timing),
* ``pool_scores.csv``: accuracy and macro precision, recall and F1 of each pool member,
* ``references.csv``: the model-based hardness references,
* ``measures.csv``: every measure on every instance (only missing or out-of-date columns are
  computed; ``measure_versions.json`` records the version each was computed at),
* ``timings.csv``: seconds per measure.

Steps whose artifact exists are skipped, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_DATASETS, TimeSeriesDataset, check_dataset, load_ucr
from .evaluation import CorrelationStudy, spearman_against_reference
from .measures import HardnessEvaluator, default_measures
from .pool import (
    OutOfFoldProbabilities,
    cross_val_pool_probabilities,
    default_pool,
    member_signature,
    pool_signature,
)
from .pool.classifiers import PoolMember, fast_pool
from .pool.out_of_fold import DEFAULT_CV
from .reference import reference_hardness
from .seeds import SEEDS

logger = logging.getLogger(__name__)


def _stored_members(path: Path, pool: Sequence[PoolMember]) -> dict[str, tuple[np.ndarray, float]]:
    """Out-of-fold probabilities on disk that are still current, as ``name -> (values, seconds)``.

    A member is current when its settings are the ones it was run with, so adding a member to the
    pool costs that member alone. Files written before members were signed one by one carry the
    signature of the whole pool; they are read back as long as that pool is a prefix of this one.
    """
    if not path.exists():
        return {}
    stored = np.load(path, allow_pickle=False)
    names = [str(name) for name in stored["model_names"]]
    if "member_signatures" in stored:
        signatures = dict(zip(names, map(str, stored["member_signatures"]), strict=True))
    elif (
        "signature" in stored
        and names == [name for name, _ in pool[: len(names)]]
        and str(stored["signature"]) == pool_signature(pool[: len(names)])
    ):
        signatures = {name: member_signature(model) for name, model in pool[: len(names)]}
    else:
        logger.warning("%s was made by another pool; recomputing", path)
        return {}
    if int(stored["n_folds"]) != DEFAULT_CV:
        return {}
    seconds = stored["seconds"] if "seconds" in stored else np.full(len(names), np.nan)
    current = {name: member_signature(model) for name, model in pool}
    return {
        name: (stored["values"][j], float(seconds[j]))
        for j, name in enumerate(names)
        if signatures[name] == current.get(name)
    }


def _save_probabilities(
    path: Path, pool: Sequence[PoolMember], done: dict[str, tuple[np.ndarray, float]], classes
) -> None:
    members = [(name, model) for name, model in pool if name in done]
    np.savez(
        path,
        values=np.stack([done[name][0] for name, _ in members]),
        model_names=np.array([name for name, _ in members]),
        member_signatures=np.array([member_signature(model) for _, model in members]),
        classes=classes,
        n_folds=DEFAULT_CV,
        seconds=np.array([done[name][1] for name, _ in members]),
    )


def _pool_predictions(
    dataset: TimeSeriesDataset, seed: int, path: Path, pool: Sequence[PoolMember]
) -> OutOfFoldProbabilities:
    """Out-of-fold probabilities of the pool, running only the members not already on disk.

    New members are run on the same folds as the stored ones (they depend on the labels and the
    seed alone), and the file is rewritten after each, so an interruption keeps what finished.
    """
    done = _stored_members(path, pool)
    classes = np.unique(dataset.y)
    for name, model in pool:
        if name in done:
            continue
        run_member = cross_val_pool_probabilities(
            dataset.X, dataset.y, [(name, model)], random_state=seed
        )
        done[name] = (run_member.values[0], run_member.seconds[name])
        _save_probabilities(path, pool, done, classes)
    names = [name for name, _ in pool]
    return OutOfFoldProbabilities(
        np.stack([done[name][0] for name in names]),
        names,
        classes,
        DEFAULT_CV,
        {name: done[name][1] for name in names if not np.isnan(done[name][1])},
    )


def _compute_missing_measures(dataset: TimeSeriesDataset, seed: int, folder: Path) -> pd.DataFrame:
    """Measures of the dataset, computing only the columns not yet on disk or out of date.

    Adding a measure to the pipeline therefore costs that measure alone, and a measure whose
    definition changed (its ``version``) is recomputed; the others are read back. Columns stored
    before versions were recorded count as version 1.

    Each measure is written as soon as it finishes, so an interruption or a failing measure loses
    nothing that was already computed: the next call resumes with the measures still missing.
    """
    measures_path, timings_path = folder / "measures.csv", folder / "timings.csv"
    versions_path = folder / "measure_versions.json"
    stored = pd.read_csv(measures_path) if measures_path.exists() else pd.DataFrame()
    versions = json.loads(versions_path.read_text()) if versions_path.exists() else {}
    seconds = (
        pd.read_csv(timings_path, index_col=0)["seconds"].to_dict() if timings_path.exists() else {}
    )

    wanted = default_measures(seed)
    missing = [
        m for m in wanted if m.name not in stored.columns or versions.get(m.name, 1) != m.version
    ]
    by_name = {m.name: m for m in wanted}

    if missing:
        evaluator = HardnessEvaluator(missing)

        def keep(name: str, scores: np.ndarray) -> None:
            stored[name] = scores
            versions[name] = by_name[name].version
            seconds[name] = evaluator.timings[name]
            stored.to_csv(measures_path, index=False)
            versions_path.write_text(json.dumps(versions, indent=1))
            pd.Series(seconds, name="seconds").to_csv(timings_path)

        evaluator.compute(dataset.X, dataset.y, on_result=keep)

    measures = stored[[m.name for m in wanted]]
    measures.to_csv(measures_path, index=False)
    return measures


def run_dataset(
    dataset: TimeSeriesDataset, seed: int, out_dir: Path, fast: bool = False
) -> pd.DataFrame:
    """Run the protocol on one dataset and seed; returns Spearman rho per reference and measure."""
    folder = out_dir / f"seed={seed}" / dataset.name
    folder.mkdir(parents=True, exist_ok=True)
    check_dataset(dataset)

    pool = fast_pool(seed) if fast else default_pool(seed)
    predictions = _pool_predictions(dataset, seed, folder / "oof_probabilities.npz", pool)
    if predictions.seconds:
        pd.Series(predictions.seconds, name="seconds").rename_axis("model").to_csv(
            folder / "pool_timings.csv"
        )
    pool_scores = predictions.scores(dataset.y)
    pool_scores.to_csv(folder / "pool_scores.csv", index=False)
    logger.info("%s pool quality:\n%s", dataset.name, pool_scores)

    references = pd.DataFrame(reference_hardness(dataset.y, predictions))
    references.to_csv(folder / "references.csv", index=False)

    measures = _compute_missing_measures(dataset, seed, folder)

    return pd.DataFrame(
        {name: spearman_against_reference(measures, ref) for name, ref in references.items()}
    )


def run(
    datasets: Sequence[str], seeds: Sequence[int], out_dir: Path, fast: bool = False
) -> dict[str, CorrelationStudy]:
    """Run every dataset and seed; correlations are averaged over seeds within a dataset."""
    per_seed: dict[str, dict[str, list[pd.DataFrame]]] = {}
    for name in datasets:
        dataset = load_ucr(name)
        for seed in seeds:
            logger.info("running %s, seed %d", name, seed)
            rho = run_dataset(dataset, seed, out_dir, fast)
            for reference in rho.columns:
                per_seed.setdefault(reference, {}).setdefault(name, []).append(rho[reference])

    studies = {}
    for reference, by_dataset in per_seed.items():
        table = pd.DataFrame(
            {name: pd.concat(rows, axis=1).mean(axis=1) for name, rows in by_dataset.items()}
        ).T
        table.to_csv(out_dir / f"correlation_{reference}.csv")
        studies[reference] = CorrelationStudy(table)
    return studies


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--fast", action="store_true", help="three-member pool, for smoke runs")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for reference, study in run(args.datasets, args.seeds, args.out, args.fast).items():
        print(f"\n=== reference: {reference} ===")
        print(study.summary().round(3).to_string())


if __name__ == "__main__":
    main()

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

from study.progress import Progress, configure_logging
from study.settings import ROOT, SEEDS
from tsihm.data import (
    TimeSeriesDataset,
    add_dataset_arguments,
    check_dataset,
    completed,
    load_ucr,
    selected_datasets,
    smallest_first,
)
from tsihm.evaluation import CorrelationStudy, spearman_against_reference
from tsihm.measures import BaseTSMeasure, HardnessEvaluator, default_measures
from tsihm.pool import (
    OutOfFoldProbabilities,
    cross_val_pool_probabilities,
    default_pool,
    member_signature,
    pool_signature,
)
from tsihm.pool.classifiers import PoolMember, fast_pool
from tsihm.pool.out_of_fold import DEFAULT_CV
from tsihm.reference import reference_hardness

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


def _lent_by_other_seeds(
    folder: Path, candidates: Sequence[BaseTSMeasure]
) -> dict[str, tuple[np.ndarray, float, int]]:
    """Scores of seed-independent measures already computed in a run of another seed.

    ``{name: (scores, seconds, version)}``. A measure that is a deterministic function of the
    dataset gives the same scores whatever the seed, so recomputing it per seed is wasted time,
    which for the DTW-based ones is most of the cost of the measures.
    """
    lent: dict[str, tuple[np.ndarray, float, int]] = {}
    wanted = {m.name: m for m in candidates if not m.seed_dependent}
    for sibling in sorted(folder.parent.parent.glob(f"seed=*/{folder.name}")):
        if sibling == folder or not (sibling / "measures.csv").exists():
            continue
        stored = pd.read_csv(sibling / "measures.csv")
        versions_path, timings_path = sibling / "measure_versions.json", sibling / "timings.csv"
        versions = json.loads(versions_path.read_text()) if versions_path.exists() else {}
        timings = (
            pd.read_csv(timings_path, index_col=0)["seconds"].to_dict()
            if timings_path.exists()
            else {}
        )
        for name, measure in wanted.items():
            if name not in lent and name in stored and versions.get(name, 1) == measure.version:
                lent[name] = (stored[name].to_numpy(), timings.get(name, np.nan), measure.version)
    return lent


def _compute_missing_measures(
    dataset: TimeSeriesDataset, seed: int, folder: Path, share_across_seeds: bool = False
) -> pd.DataFrame:
    """Measures of the dataset, computing only the columns not yet on disk or out of date.

    Adding a measure to the pipeline therefore costs that measure alone, and a measure whose
    definition changed (its ``version``) is recomputed; the others are read back. Columns stored
    before versions were recorded count as version 1.

    With ``share_across_seeds`` (for datasets that are the same whatever the seed), a missing
    measure that does not depend on the seed is taken from a run of another seed if there is one.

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

    def save() -> None:
        stored.to_csv(measures_path, index=False)
        versions_path.write_text(json.dumps(versions, indent=1))
        pd.Series(seconds, name="seconds").to_csv(timings_path)

    if missing and share_across_seeds:
        lent = _lent_by_other_seeds(folder, missing)
        for name, (scores, took, version) in lent.items():
            stored[name], versions[name], seconds[name] = scores, version, took
        missing = [m for m in missing if m.name not in lent]
        save()

    if missing:
        evaluator = HardnessEvaluator(missing)

        def keep(name: str, scores: np.ndarray) -> None:
            stored[name] = scores
            versions[name] = by_name[name].version
            seconds[name] = evaluator.timings[name]
            save()

        evaluator.compute(dataset.X, dataset.y, on_result=keep)

    measures = stored[[m.name for m in wanted]]
    measures.to_csv(measures_path, index=False)
    return measures


def run_dataset(
    dataset: TimeSeriesDataset,
    seed: int,
    out_dir: Path,
    fast: bool = False,
    share_across_seeds: bool = False,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Run the protocol on one dataset and seed; returns Spearman rho per reference and measure.

    ``n_jobs`` is the number of cores the pool members use; it does not change what they predict.

    ``share_across_seeds`` is for datasets that do not change with the seed (the real ones, not the
    synthetic conditions): seed-independent measures are then computed once and lent to the others.
    """
    check_dataset(dataset)
    folder = out_dir / f"seed={seed}" / dataset.name
    folder.mkdir(parents=True, exist_ok=True)

    pool = fast_pool(seed) if fast else default_pool(seed, n_jobs)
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

    measures = _compute_missing_measures(dataset, seed, folder, share_across_seeds)

    return pd.DataFrame(
        {name: spearman_against_reference(measures, ref) for name, ref in references.items()}
    )


def collect(out_dir: Path, seeds: Sequence[int]) -> dict[str, pd.DataFrame]:
    """Spearman rho of every measure, per reference (rows: datasets, columns: measures).

    Read from the artifacts on disk, so the table covers every finished dataset of the folder,
    whatever the last call was asked for, and a partial rerun never shrinks it. Datasets listed in
    ``skipped.csv`` are left out. Correlations are averaged over seeds within a dataset.
    """
    tables: dict[str, dict[str, pd.Series]] = {}
    for name in completed(out_dir, None, seeds):
        per_seed: dict[str, list[pd.Series]] = {}
        for seed in seeds:
            folder = out_dir / f"seed={seed}" / name
            measures, references = (
                pd.read_csv(folder / "measures.csv"),
                pd.read_csv(folder / "references.csv"),
            )
            for reference in references:
                per_seed.setdefault(reference, []).append(
                    spearman_against_reference(measures, references[reference])
                )
        for reference, rows in per_seed.items():
            tables.setdefault(reference, {})[name] = pd.concat(rows, axis=1).mean(axis=1)
    return {reference: pd.DataFrame(rows).T for reference, rows in tables.items()}


def _record_skipped(out_dir: Path, attempted: Sequence[str], reasons: dict[str, str]) -> None:
    """Update ``skipped.csv``: drop the datasets that ran this time, add the ones that did not."""
    path = out_dir / "skipped.csv"
    previous = pd.read_csv(path, index_col=0)["reason"].to_dict() if path.exists() else {}
    kept = {name: why for name, why in previous.items() if name not in attempted}
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.Series({**kept, **reasons}, name="reason", dtype=object).rename_axis("dataset").to_csv(path)


def run(
    datasets: Sequence[str],
    seeds: Sequence[int],
    out_dir: Path,
    fast: bool = False,
    max_instances: int | None = None,
    n_jobs: int = 1,
    max_cost: float | None = None,
) -> dict[str, CorrelationStudy]:
    """Run every dataset and seed, then summarise every finished dataset of the folder.

    A dataset the protocol cannot support (a class with fewer series than folds, missing values),
    that is larger than ``max_instances`` series or whose ``n^2 * length`` is above ``max_cost``, or that fails (out of memory, a numerical error) is
    recorded in ``skipped.csv`` with the reason and the run goes on with the next one: one dataset
    must not lose the days of the others.
    """
    reasons: dict[str, str] = {}
    progress = Progress(len(datasets) * len(seeds), "experiment")
    for name in smallest_first(datasets, out_dir / "datasets.csv"):
        finished = 0
        try:
            dataset = load_ucr(name)
            check_dataset(dataset)
            if max_instances is not None and dataset.n_instances > max_instances:
                raise ValueError(f"{dataset.n_instances} series, more than {max_instances}")
            cost = distance_cost(dataset)
            if max_cost is not None and cost > max_cost:
                raise ValueError(f"n^2 * length = {cost:.2e}, more than {max_cost:.0e}")
            for seed in seeds:
                logger.info("running %s, seed %d", name, seed)
                run_dataset(dataset, seed, out_dir, fast, share_across_seeds=True, n_jobs=n_jobs)
                finished += 1
                progress.step(f"{name} seed {seed}")
        except Exception as error:  # noqa: BLE001 - see the docstring
            logger.warning("skipping %s: %s", name, error)
            reasons[name] = f"{type(error).__name__}: {error}"
            progress.skip(f"{name} skipped", len(seeds) - finished)
    _record_skipped(out_dir, datasets, reasons)
    return write_correlations(out_dir, seeds)


def distance_cost(dataset: TimeSeriesDataset) -> float:
    """``n^2 * length``: how the cost of the distance matrices, which dominate the measures, grows."""
    return float(dataset.n_instances) ** 2 * dataset.X.shape[1]


def write_correlations(out_dir: Path, seeds: Sequence[int]) -> dict[str, CorrelationStudy]:
    """Write ``correlation_<reference>.csv`` from every finished dataset of the folder."""
    studies = {}
    for reference, table in collect(out_dir, seeds).items():
        table.to_csv(out_dir / f"correlation_{reference}.csv")
        studies[reference] = CorrelationStudy(table)
    return studies


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_dataset_arguments(parser)
    parser.add_argument(
        "--max-instances", type=int, default=None, help="skip datasets with more series than this"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--fast", action="store_true", help="three-member pool, for smoke runs")
    parser.add_argument(
        "--jobs", type=int, default=1, help="cores for the pool members (-1: all); same results"
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="skip datasets whose n^2 * length is larger than this (e.g. 5e9)",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="run nothing: rebuild correlation_*.csv from the datasets already on disk",
    )
    args = parser.parse_args(argv)

    configure_logging()
    datasets = selected_datasets(args)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.collect_only:
        studies = write_correlations(out, args.seeds)
    else:
        studies = run(
            datasets, args.seeds, out, args.fast, args.max_instances, args.jobs, args.max_cost
        )
    for reference, study in studies.items():
        print(f"\n=== reference: {reference} ===")
        print(study.summary().round(3).to_string())


if __name__ == "__main__":
    main()

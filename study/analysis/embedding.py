"""Does a two-dimensional map of the measures separate the hard series from the easy ones?

In the spirit of instance space analysis (Smith-Miles; PyHard): each series is a point described by
its measures, projected to the plane, and the question is whether hardness has a place there. Two
projections of the within-dataset ranks of the measures: PCA, which does not look at hardness, and
PLS, whose two axes are chosen to follow it. Hard means the top quartile of the reference. The
separation is the cross-validated AUC of a logistic regression on the two coordinates, set between
two bounds: the best single measure (picked on the same series, so an optimistic bound) and a
logistic regression on all of them. Ranks, PCA and PLS are fitted inside each training fold.

The coordinates of every dataset are kept for plotting.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from study.analysis.combination import unit_ranks
from study.analysis.runs import read_run
from study.settings import ROOT, SEEDS
from tsihm.data import add_dataset_filter, completed
from tsihm.reference import REFERENCES

MIN_PER_SIDE = 10
FOLDS = 5


def hard_labels(reference: np.ndarray) -> np.ndarray | None:
    """The top quartile of the reference (everything above zero when a coarse reference piles up there)."""
    hard = reference >= np.quantile(reference, 0.75)
    if hard.all():
        hard = reference > 0
    if min(hard.sum(), (~hard).sum()) < MIN_PER_SIDE:
        return None
    return hard


def ranks_against(reference_values: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values`` ranked against ``reference_values``, column by column, on [0, 1]; ties share their mean rank.

    With the same array for both it is :func:`unit_ranks` up to scale. With a held-out fold as
    ``values`` it ranks the new series against the training ones, so the fold does not shape its own scale.
    """
    out = np.empty(values.shape)
    for j in range(values.shape[1]):
        sorted_ref = np.sort(reference_values[:, j])
        low = np.searchsorted(sorted_ref, values[:, j], side="left")
        high = np.searchsorted(sorted_ref, values[:, j], side="right")
        out[:, j] = (low + high) / 2 / len(sorted_ref)
    return out


def cross_validated_auc(
    measures: np.ndarray,
    hard: np.ndarray,
    reference: np.ndarray | None = None,
    projection: str | None = None,
) -> float:
    """AUC of a logistic regression on the ranks of ``measures`` (raw values), or on their projection.

    Everything learned from the data is learned on the training folds only: the ranks (a held-out
    series is ranked against the training ones), the PCA axes (``projection="pca"``) and the PLS axes
    (``projection="pls"``, which also look at ``reference`` and so would leak the answer).
    """
    scores = np.empty(len(hard))
    for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(measures, hard):
        fit = ranks_against(measures[train], measures[train])
        apply = ranks_against(measures[train], measures[test])
        if projection == "pca":
            pca = PCA(2).fit(fit)
            fit, apply = pca.transform(fit), pca.transform(apply)
        elif projection == "pls":
            pls = PLSRegression(2).fit(fit, reference[train])
            fit, apply = pls.transform(fit), pls.transform(apply)
        model = LogisticRegression(max_iter=1000).fit(fit, hard[train])
        scores[test] = model.predict_proba(apply)[:, 1]
    return float(roc_auc_score(hard, scores))


def embed(measures: pd.DataFrame, reference: np.ndarray) -> tuple[pd.DataFrame, dict[str, float]]:
    """Coordinates of every series and the AUC of each projection, for one dataset and reference.

    The coordinates use all the series and are for plotting; the AUCs refit every step per fold.
    """
    hard = hard_labels(reference)
    values = measures.to_numpy(float)
    ranks = unit_ranks(values)
    pca = PCA(2).fit_transform(ranks)
    pls = PLSRegression(2).fit(ranks, reference).transform(ranks)
    coordinates = pd.DataFrame(
        {"pca_1": pca[:, 0], "pca_2": pca[:, 1], "pls_1": pls[:, 0], "pls_2": pls[:, 1]}
    )
    if hard is None:
        return coordinates, dict.fromkeys(
            ("auc_pca", "auc_pls", "auc_best_single", "auc_all"), np.nan
        )
    single = [roc_auc_score(hard, ranks[:, j]) for j in range(ranks.shape[1])]
    return coordinates, {
        "auc_pca": cross_validated_auc(values, hard, projection="pca"),
        "auc_pls": cross_validated_auc(values, hard, reference, projection="pls"),
        "auc_best_single": float(max(single)),
        "auc_all": cross_validated_auc(values, hard),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    args = parser.parse_args(argv)

    out = args.artifacts / "embedding"
    out.mkdir(parents=True, exist_ok=True)
    seed = args.seeds[0]
    datasets = completed(args.artifacts, args.datasets, args.seeds)
    rows: dict[str, dict[str, dict[str, float]]] = {kind: {} for kind in REFERENCES}
    for name in datasets:
        measures, references = read_run(args.artifacts, name, seed)
        measures = measures.loc[:, measures.notna().all() & (measures.nunique() > 1)]
        for kind in REFERENCES:
            coordinates, rows[kind][name] = embed(measures, references[kind].to_numpy(float))
            coordinates.assign(reference=references[kind]).to_csv(
                out / f"coordinates_{kind}_{name}.csv", index=False
            )
    for kind, by_dataset in rows.items():
        table = pd.DataFrame(by_dataset).T
        table.to_csv(out / f"auc_{kind}.csv")
        print(f"\n{'=' * 8} reference: {kind} (seed {seed}) {'=' * 8}")
        print(table.agg(["mean", "min"]).round(3).to_string())


if __name__ == "__main__":
    main()

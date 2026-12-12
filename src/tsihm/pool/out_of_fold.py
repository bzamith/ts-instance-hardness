"""Out-of-fold class probabilities of a pool.

Every instance is predicted by models that never saw it, so what is measured is generalisation
error, not memorisation. All members share one set of folds: splitting separately per member
would add split variance to the disagreement between members, which is the signal hardness is
read from. The result is reusable: compute once, derive as many references as needed.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import log_loss, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from .classifiers import PoolMember, default_pool

DEFAULT_CV = 5


@dataclass(frozen=True)
class OutOfFoldProbabilities:
    """Out-of-fold probabilities of every pool member.

    Attributes
    ----------
    values : (n_models, n, n_classes) array
        ``values[j, i, c]`` is the probability member ``j`` gave class ``c`` for instance ``i``,
        from the copy trained without the fold of ``i``. Columns follow ``classes``.
    classes : (n_classes,) array
        The class labels of the columns (``0..C-1`` for the encoded datasets of this package).
    """

    values: np.ndarray
    model_names: list[str]
    classes: np.ndarray
    n_folds: int
    #: Seconds each member took to fit and predict every fold; empty if not recorded.
    seconds: dict[str, float] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> OutOfFoldProbabilities:
        """Read the ``oof_probabilities.npz`` written by a run (the seconds are not kept in it)."""
        stored = np.load(path, allow_pickle=False)
        return cls(
            stored["values"],
            [str(name) for name in stored["model_names"]],
            stored["classes"],
            int(stored["n_folds"]),
        )

    @property
    def n_models(self) -> int:
        return self.values.shape[0]

    def predictions(self) -> np.ndarray:
        """Predicted labels, shape ``(n_models, n)``."""
        return self.classes[self.values.argmax(axis=2)]

    def calibration(self, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
        """Quality of the probabilities themselves: log-loss, Brier score and expected calibration error.

        ECE bins instances by confidence (the largest probability) and averages the gap between
        confidence and accuracy, weighted by bin size. Lower is better for all three.
        """
        y = np.asarray(y)
        truth = np.searchsorted(self.classes, y)
        onehot = np.eye(len(self.classes))[truth]
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        rows = []
        for name, proba in zip(self.model_names, self.values, strict=True):
            confidence = proba.max(axis=1)
            hit = proba.argmax(axis=1) == truth
            ece = 0.0
            for low, high in zip(edges[:-1], edges[1:], strict=True):
                in_bin = (confidence > low) & (confidence <= high)
                if in_bin.any():
                    ece += in_bin.mean() * abs(hit[in_bin].mean() - confidence[in_bin].mean())
            rows.append(
                {
                    "model": name,
                    "log_loss": log_loss(
                        truth, np.clip(proba, 1e-12, 1), labels=range(len(self.classes))
                    ),
                    "brier": float(((proba - onehot) ** 2).sum(axis=1).mean()),
                    "ece": ece,
                }
            )
        return pd.DataFrame(rows)

    def scores(self, y: np.ndarray) -> pd.DataFrame:
        """Out-of-fold quality of each member, best accuracy first.

        Precision, recall and F1 are macro-averaged (every class weighs the same), so they expose
        members that do well only on the larger classes, which accuracy hides. Worth reading
        before trusting any reference: a member close to chance contributes its own
        incompetence to the hardness as though it were difficulty in the data.
        """
        y = np.asarray(y)
        rows = []
        for name, predicted in zip(self.model_names, self.predictions(), strict=True):
            precision, recall, f1, _ = precision_recall_fscore_support(
                y, predicted, average="macro", zero_division=0
            )
            rows.append(
                {
                    "model": name,
                    "accuracy": float((predicted == y).mean()),
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }
            )
        table = pd.DataFrame(rows).merge(self.calibration(y), on="model")
        return table.sort_values("accuracy", ascending=False).reset_index(drop=True)


def pool_signature(pool: Sequence[PoolMember], cv: int = DEFAULT_CV) -> str:
    """Short hash of the members and their settings, to tell whether stored predictions are current."""
    description = repr([(name, repr(estimator)) for name, estimator in pool]) + f"|cv={cv}"
    return hashlib.sha1(description.encode()).hexdigest()[:12]


def member_signature(estimator: BaseEstimator) -> str:
    """Short hash of one member's settings, to tell whether its stored predictions are current.

    ``n_jobs`` is left out: it changes how fast a member runs, not what it predicts.
    """
    serial = clone(estimator)
    serial.set_params(**{key: 1 for key in serial.get_params() if key.endswith("n_jobs")})
    return hashlib.sha1(repr(serial).encode()).hexdigest()[:12]


def _aligned_probabilities(model: BaseEstimator, X: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """``predict_proba`` with a column for every class, even one absent from the training fold."""
    proba = np.zeros((len(X), len(classes)))
    columns = np.searchsorted(classes, model.classes_)
    proba[:, columns] = model.predict_proba(X)
    return proba


def cross_val_pool_probabilities(
    X: np.ndarray,
    y: np.ndarray,
    pool: Sequence[PoolMember] | None = None,
    cv: int = DEFAULT_CV,
    random_state: int = 0,
) -> OutOfFoldProbabilities:
    """Run a pool under stratified K-fold cross-validation.

    Raises
    ------
    ValueError
        If the pool is empty or the smallest class has fewer than ``cv`` instances.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    members = list(default_pool(random_state) if pool is None else pool)
    if not members:
        raise ValueError("the pool cannot be empty")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X and y differ in length: {X.shape[0]} vs {y.shape[0]}")

    classes = np.unique(y)
    smallest = int(np.bincount(np.searchsorted(classes, y)).min())
    if smallest < cv:
        raise ValueError(f"the smallest class has {smallest} instances, fewer than cv={cv}")

    folds = list(StratifiedKFold(cv, shuffle=True, random_state=random_state).split(X, y))
    values = np.zeros((len(members), len(y), len(classes)))
    seconds = {}
    for j, (name, estimator) in enumerate(members):
        started = time.perf_counter()
        for train, test in folds:
            fitted = clone(estimator).fit(X[train], y[train])
            values[j, test] = _aligned_probabilities(fitted, X[test], classes)
        seconds[name] = time.perf_counter() - started
    return OutOfFoldProbabilities(values, [name for name, _ in members], classes, cv, seconds)

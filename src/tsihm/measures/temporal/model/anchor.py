"""Out-of-fold probabilities of the true class for variants of each series.

Several measures ask how a classifier's confidence in the true class moves when a series is
perturbed, occluded, simplified or patched. They all need the same thing: a model that never saw the
series, queried on a set of variants of it. This builds that once.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from aeon.classification.convolution_based import RocketClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

#: ``variants(i)`` returns the series to score for instance ``i``, shape ``(q, T)``.
Variants = Callable[[int], np.ndarray]


def default_anchor() -> RocketClassifier:
    """ROCKET with a logistic head, so that probabilities are graded rather than one-hot."""
    return RocketClassifier(
        n_kernels=500, estimator=LogisticRegression(max_iter=1000), random_state=0
    )


def own_class_probabilities(
    X: np.ndarray,
    y: np.ndarray,
    variants: Variants,
    factory: Callable[[], object] = default_anchor,
    n_splits: int = 5,
    random_state: int = 0,
    return_correct: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """``P(y_i | variant)`` for every variant of every series, shape ``(n, q)``.

    Each series is scored by an anchor fitted on the other folds of a stratified split. With
    ``return_correct`` a boolean array of the same shape is returned too, true where the true class is
    the anchor's most probable one.
    """
    out = correct = None
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=random_state)
    for train, test in folds.split(X, y):
        anchor = factory().fit(X[train], y[train])
        column = {label: i for i, label in enumerate(anchor.classes_)}
        stack = np.stack([variants(i) for i in test])  # (test, q, T)
        proba = anchor.predict_proba(stack.reshape(-1, X.shape[1]))
        proba = proba.reshape(len(test), stack.shape[1], -1)
        columns = [column[label] for label in y[test]]
        own = proba[np.arange(len(test)), :, columns]
        if out is None:
            out = np.empty((len(y), stack.shape[1]))
            correct = np.empty((len(y), stack.shape[1]), dtype=bool)
        out[test] = own
        correct[test] = proba.argmax(axis=2) == np.array(columns)[:, None]
    return (out, correct) if return_correct else out

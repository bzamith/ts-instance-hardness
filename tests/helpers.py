"""Helpers shared by the test modules."""

import numpy as np
from sklearn.model_selection import StratifiedKFold


def flipped_vs_rest(score, y, flipped):
    """Mean score of the instances whose label was flipped, and of all the others."""
    rest = np.setdiff1d(np.arange(len(y)), flipped)
    return score[flipped].mean(), score[rest].mean()


class ToyAnchor:
    """Anchor whose probability of class 1 is a sigmoid of the mean of one region of the series."""

    def __init__(self, region=None):
        self.region = region if region is not None else slice(0, 10)
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-3 * X[:, self.region].mean(axis=1)))
        return np.column_stack([1 - p, p])


class BlindAnchor(ToyAnchor):
    def predict_proba(self, X):
        return np.full((len(X), 2), 0.5)


def row_keys(array):
    return {np.asarray(row).tobytes() for row in np.atleast_2d(array)}


def assert_fitted_only_on_training_folds(fits, X, y, n_splits, random_state):
    """Each fitted array must lie inside the training part of one fold, and no fold's test rows may
    be in the arrays fitted for it. Rows are unique, so membership is exact."""
    folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=random_state).split(X, y))
    assert fits, "the spy was never fitted: the measure does not use it"
    for fitted in fits:
        keys = row_keys(fitted)
        assert any(keys <= row_keys(X[train]) for train, _ in folds), "fitted on held-out data"

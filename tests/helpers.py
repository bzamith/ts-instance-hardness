"""Helpers shared by the test modules."""

import numpy as np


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

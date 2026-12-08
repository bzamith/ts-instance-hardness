"""Likelihood measures: how probable the instance's class is under calibrated naive Bayes."""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import GaussianNB


def class_probabilities(
    F: np.ndarray, y: np.ndarray, n_jobs: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated Gaussian naive Bayes probabilities, with uniform priors."""
    classes = np.unique(y)
    model = CalibratedClassifierCV(
        GaussianNB(priors=np.full(len(classes), 1 / len(classes))),
        method="sigmoid",
        cv=3,
        ensemble=False,
        n_jobs=n_jobs,
    ).fit(F, y)
    return model.predict_proba(F), model.classes_


def class_likelihood(proba: np.ndarray, classes: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CL: one minus the probability of the instance's own class."""
    own = proba[np.arange(len(y)), np.searchsorted(classes, y)]
    return 1.0 - own


def class_likelihood_difference(
    proba: np.ndarray, classes: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """CLD: gap between the own-class probability and the best rival's, mapped to ``[0, 1]``."""
    column = np.searchsorted(classes, y)
    rows = np.arange(len(y))
    own = proba[rows, column]
    rivals = proba.copy()
    rivals[rows, column] = -np.inf
    best_rival = np.where(np.isinf(rivals.max(axis=1)), 0.0, rivals.max(axis=1))
    return (1.0 - (own - best_rival)) / 2.0

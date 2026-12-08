"""Feature-overlap measures (F1-F4), computed per pair of classes on the flat series."""

from __future__ import annotations

import itertools

import numpy as np


def _overlap_bounds(F: np.ndarray, y: np.ndarray, first: int, second: int):
    """Per-feature overlap interval ``(max of minima, min of maxima)`` of two classes."""
    a, b = F[y == first], F[y == second]
    low = np.maximum(a.min(axis=0), b.min(axis=0))
    high = np.minimum(a.max(axis=0), b.max(axis=0))
    return (y == first) | (y == second), low, high


def feature_overlap(F: np.ndarray, y: np.ndarray) -> np.ndarray:
    """F1: share of features in which the instance lies inside a class-overlap region."""
    scores = np.zeros(len(y))
    classes = np.unique(y)
    if len(classes) < 2:
        return scores
    for first, second in itertools.combinations(classes, 2):
        mask, low, high = _overlap_bounds(F, y, first, second)
        inside = (F[mask] > low) & (F[mask] < high)
        scores[mask] += inside.mean(axis=1)
    return np.clip(scores / (len(classes) - 1), 0.0, 1.0)


def directional_overlap(F: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The per-feature overlap term of F2-F4, shape ``(n, n_features)``."""
    classes = np.unique(y)
    total = np.zeros(F.shape)
    if len(classes) < 2:
        return total
    for first, second in itertools.combinations(classes, 2):
        mask, low, high = _overlap_bounds(F, y, first, second)
        width = high - low
        with np.errstate(divide="ignore", invalid="ignore"):
            position = (high - F[mask]) / width
        term = np.where(np.abs(width) > 1e-15, 1.0 / (1.0 + np.abs(0.5 - position)), 1.0)
        total[mask] += term
    return total / (len(classes) * (len(classes) - 1) / 2)

"""Class-balance measures: how rare the instance's class is."""

from __future__ import annotations

import numpy as np


def minority_value(y: np.ndarray) -> np.ndarray:
    """MV: one minus the class size over the size of the largest class."""
    counts = np.bincount(y)
    return 1.0 - counts[y] / counts.max()


def class_balance(y: np.ndarray) -> np.ndarray:
    """CB: skewness of the instance's class."""
    counts = np.bincount(y)
    n_classes = len(counts)
    return (1.0 - counts[y] / len(y) + 1.0 / n_classes) * (n_classes / (n_classes + 1))

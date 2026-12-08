"""Neighbourhood measures (Smith et al., 2014; Lorena et al., 2019) on a distance matrix.

All of them read a precomputed pairwise distance matrix ``D`` and the labels, so the same
code serves Euclidean, DTW or any other metric.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree

from ...distances import Neighborhood


def nearest_friend_and_enemy(D: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to each instance's nearest friend and nearest enemy (``inf`` if none)."""
    masked = D.astype(float, copy=True)
    np.fill_diagonal(masked, np.inf)
    same = y[:, None] == y[None, :]
    nearest_friend = np.where(same, masked, np.inf).min(axis=1)
    nearest_enemy = np.where(~same, masked, np.inf).min(axis=1)
    return nearest_friend, nearest_enemy


def kdn(neighborhood: Neighborhood, y: np.ndarray, k: int = 5) -> np.ndarray:
    """Fraction of the ``k`` nearest neighbours with a different label."""
    neighbors = neighborhood.knn(k)
    return (y[neighbors] != y[:, None]).mean(axis=1)


def n1(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fraction of an instance's minimum-spanning-tree neighbours with a different label."""
    # scipy reads zeros as missing edges, so identical series get a vanishing weight instead.
    weights = np.where(D > 0, D, 1e-12)
    np.fill_diagonal(weights, 0.0)
    tree = minimum_spanning_tree(weights).toarray()
    linked = (tree > 0) | (tree.T > 0)
    different = y[:, None] != y[None, :]
    degree = linked.sum(axis=1)
    return np.divide(
        (linked & different).sum(axis=1), degree, out=np.zeros(len(y)), where=degree > 0
    )


def n2(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``1 - 1 / (intra / extra + 1)``: nearest-friend over nearest-enemy distance."""
    friend, enemy = nearest_friend_and_enemy(D, y)
    friend = np.where(np.isinf(friend), 0.0, friend)
    ratio = friend / np.maximum(enemy, 1e-15)
    return 1.0 - 1.0 / (ratio + 1.0)


def lsc(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One minus the share of the class lying closer than the nearest enemy (local set)."""
    _, enemy = nearest_friend_and_enemy(D, y)
    masked = D.astype(float, copy=True)
    np.fill_diagonal(masked, np.inf)
    same = y[:, None] == y[None, :]
    local = (same & (masked < enemy[:, None])).sum(axis=1)
    others_in_class = same.sum(axis=1) - 1
    return np.where(others_in_class > 0, 1.0 - local / np.maximum(others_in_class, 1), 1.0)


def lsr(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One minus the radius of the local set relative to the farthest member of the class."""
    masked = D.astype(float, copy=True)
    np.fill_diagonal(masked, np.nan)
    same = y[:, None] == y[None, :]
    _, enemy = nearest_friend_and_enemy(D, y)
    with np.errstate(all="ignore"):
        farthest = np.nanmax(np.where(same, masked, np.nan), axis=1)
    farthest = np.where(np.isnan(farthest), 1e-15, farthest)
    return 1.0 - np.minimum(1.0, enemy / np.maximum(farthest, 1e-15))


def _nearest_enemy_index(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    different = y[:, None] != y[None, :]
    index = np.where(different, D, np.inf).argmin(axis=1)
    has_enemy = different.any(axis=1)
    return np.where(has_enemy, index, -1)


def harmfulness(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Number of instances whose nearest enemy this is, over the size of the other classes."""
    enemy = _nearest_enemy_index(D, y)
    counts = np.bincount(enemy[enemy >= 0], minlength=len(y)).astype(float)
    outside = len(y) - np.bincount(y)[y]
    return np.divide(counts, outside, out=np.zeros(len(y)), where=outside > 0)


def usefulness(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One minus the share of the class whose local set contains this instance."""
    _, enemy = nearest_friend_and_enemy(D, y)
    masked = D.astype(float, copy=True)
    np.fill_diagonal(masked, np.inf)
    same = y[:, None] == y[None, :]
    # in_local[j, i]: instance i sits inside the local set of its classmate j
    in_local = same & (masked < enemy[:, None])
    others_in_class = same.sum(axis=1) - 1
    return np.where(
        others_in_class > 0, 1.0 - in_local.sum(axis=0) / np.maximum(others_in_class, 1), 1.0
    )

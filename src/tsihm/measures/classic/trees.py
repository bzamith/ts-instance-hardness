"""Tree-based measures: where a decision tree places the instance (flat series as features)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

PRUNING_GRID = np.linspace(0.001, 0.1, num=100)


def unpruned_tree(F: np.ndarray, y: np.ndarray, random_state: int | None) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(criterion="gini", random_state=random_state).fit(F, y)


def pruned_tree(F: np.ndarray, y: np.ndarray, random_state: int | None) -> DecisionTreeClassifier:
    """Tree whose cost-complexity ``ccp_alpha`` is chosen by cross-validation."""
    search = GridSearchCV(
        DecisionTreeClassifier(criterion="gini", random_state=random_state),
        {"ccp_alpha": PRUNING_GRID},
    ).fit(F, y)
    return search.best_estimator_


def disjunct_size(tree: DecisionTreeClassifier, F: np.ndarray) -> np.ndarray:
    """DS: how small the leaf (disjunct) holding the instance is, relative to the largest."""
    leaf = tree.apply(F)
    sizes = np.bincount(leaf)[leaf]
    return 1.0 - (sizes - 1) / max(sizes.max() - 1, 1)


def disjunct_class_percentage(
    tree: DecisionTreeClassifier, F: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """DCP: share of the instance's leaf that has a different label."""
    frame = pd.DataFrame({"leaf": tree.apply(F), "label": y})
    same = frame.groupby(["leaf", "label"])["label"].transform("size")
    total = frame.groupby("leaf")["label"].transform("size")
    return 1.0 - (same / total).to_numpy()


def tree_depth(tree: DecisionTreeClassifier, F: np.ndarray) -> np.ndarray:
    """TD: depth of the instance's leaf over the depth of the tree."""
    depth = tree.get_depth()
    if depth == 0:
        return np.zeros(len(F))
    path_length = np.asarray(tree.decision_path(F).sum(axis=1)).ravel()
    return (path_length - 1) / depth

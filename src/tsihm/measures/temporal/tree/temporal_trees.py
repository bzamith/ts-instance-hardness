r"""Tree measures (DS, DCP, TD_P, TD_U) from trees whose tests are temporal.

The classical tree measures read where a decision tree places each training instance: the size and
purity of its leaf (disjunct) and the depth of that leaf. They are in-sample by definition (PyHard fits
the tree on all the data), and that is kept: the only change is the tree. A node of a *temporal* tree
tests a shape, not the value at one instant.

``shapelet`` (``STree``)
    each node draws candidate shapelets from its own series and splits on the distance to the best one
    (Ye & Keogh, 2009).
``interval`` (``ITree``)
    each node draws fresh random intervals and splits on their mean, standard deviation or slope, as in
    the Time Series Forest (Deng et al., 2013).
``proximity`` (``PTree``)
    each node holds one exemplar per class and sends a series to the branch of the nearest exemplar
    under an elastic distance (Lucas et al., 2019; the aeon ``ProximityTree``).

As in the classical measures, DS and TD_U read an unpruned tree and DCP and TD_P a pruned one. The
pruning is a fixed rule, not a search: a node with fewer than 5% of the series (and at least 5) is not
split. Candidate splits are scored by Gini gain.

The shapelet distance of a series to a candidate cut from it is zero by construction and would let the
tree isolate that series with its own subsequence, so it is replaced by the median over the others.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from aeon.classification.distance_based import ProximityTree
from aeon.distances import distance as elastic_distance

from ....distances import DistanceCache
from ...base import BaseTSMeasure
from ..model.shapelet_conflict import subsequence_distance, znormalize
from .tree_space import interval_features

KINDS: dict[str, str] = {"shapelet": "STree", "interval": "ITree", "proximity": "PTree"}
CODES: tuple[str, ...] = ("DS", "DCP", "TD_P", "TD_U")
PRUNE_FRACTION = 0.05
PRUNE_FLOOR = 5
UNPRUNED_MIN_SPLIT = 2
NO_DEPTH_LIMIT = 10**6
DERIVATIVE_METHODS = {"ddtw": "dtw", "wddtw": "wdtw"}
MIN_GAIN = 1e-12


@dataclass(frozen=True)
class TreeAssignment:
    """Where a tree places the series it was grown on."""

    leaf: np.ndarray  # (n,) leaf identifier
    depth: np.ndarray  # (n,) number of tests between the root and the leaf


# --- the measures, from a leaf assignment ---------------------------------------------------


def disjunct_size(assignment: TreeAssignment) -> np.ndarray:
    """DS: how small the leaf is, relative to the largest one."""
    sizes = np.bincount(assignment.leaf)[assignment.leaf]
    return 1.0 - (sizes - 1) / max(sizes.max() - 1, 1)


def disjunct_class_percentage(assignment: TreeAssignment, y: np.ndarray) -> np.ndarray:
    """DCP: share of the series' leaf that has another label."""
    frame = pd.DataFrame({"leaf": assignment.leaf, "label": y})
    same = frame.groupby(["leaf", "label"])["label"].transform("size")
    total = frame.groupby("leaf")["label"].transform("size")
    return 1.0 - (same / total).to_numpy()


def tree_depth(assignment: TreeAssignment) -> np.ndarray:
    """TD: depth of the leaf over the depth of the deepest leaf."""
    deepest = assignment.depth.max()
    return assignment.depth / deepest if deepest > 0 else np.zeros(len(assignment.depth))


# --- trees grown by Gini gain over temporal candidates --------------------------------------

Candidates = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def shapelet_candidates(
    n_candidates: int = 10, length_fractions: tuple[float, ...] = (0.1, 0.2, 0.3)
) -> Candidates:
    """Distances from the node's series to shapelets cut from them, shape ``(n_node, n_candidates)``."""

    def build(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        length = X.shape[1]
        sizes = sorted({min(length, max(4, int(f * length))) for f in length_fractions})
        columns = []
        for _ in range(n_candidates):
            source = int(rng.integers(len(X)))
            size = int(rng.choice(sizes))
            start = int(rng.integers(0, length - size + 1))
            d = subsequence_distance(X, znormalize(X[source, start : start + size]))
            d[source] = np.median(np.delete(d, source)) if len(d) > 1 else 0.0
            columns.append(d)
        return np.column_stack(columns)

    return build


def interval_candidates() -> Candidates:
    """Mean, std and slope of fresh random intervals, about ``sqrt(T)`` of them per node."""

    def build(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return interval_features(X, max(4, round(np.sqrt(X.shape[1]))), rng)

    return build


def best_split(features: np.ndarray, onehot: np.ndarray) -> tuple[int, float, float] | None:
    """Column, threshold and Gini gain of the best split, or ``None`` if no column separates anything."""
    m = len(features)
    total = onehot.sum(axis=0)
    parent = 1.0 - ((total / m) ** 2).sum()
    n_left = np.arange(1, m)
    n_right = m - n_left
    best: tuple[int, float, float] | None = None
    for j in range(features.shape[1]):
        order = np.argsort(features[:, j], kind="stable")
        column = features[order, j]
        left = np.cumsum(onehot[order], axis=0)[:-1]
        right = total - left
        gini = (
            n_left * (1.0 - ((left / n_left[:, None]) ** 2).sum(axis=1))
            + n_right * (1.0 - ((right / n_right[:, None]) ** 2).sum(axis=1))
        ) / m
        gain = np.where(column[1:] > column[:-1], parent - gini, -np.inf)
        k = int(gain.argmax())
        if gain[k] > MIN_GAIN and (best is None or gain[k] > best[2]):
            best = (j, float((column[k] + column[k + 1]) / 2.0), float(gain[k]))
    return best


def grow_tree(
    X: np.ndarray,
    y: np.ndarray,
    candidates: Candidates,
    min_samples_split: int,
    random_state: int,
    max_depth: int = NO_DEPTH_LIMIT,
) -> TreeAssignment:
    """Grow a tree on ``X`` and report where each series ends up."""
    rng = np.random.default_rng(random_state)
    onehot = np.eye(int(y.max()) + 1)[y]
    leaf, depth = np.empty(len(y), dtype=int), np.empty(len(y), dtype=int)
    n_leaves = 0
    pending = [(np.arange(len(y)), 0)]
    while pending:
        members, level = pending.pop()
        split = None
        if (
            len(members) >= min_samples_split
            and level < max_depth
            and len(np.unique(y[members])) > 1
        ):
            features = candidates(X[members], rng)
            split = best_split(features, onehot[members])
        if split is None:
            leaf[members], depth[members] = n_leaves, level
            n_leaves += 1
            continue
        column, threshold, _ = split
        goes_left = features[:, column] <= threshold
        pending += [(members[goes_left], level + 1), (members[~goes_left], level + 1)]
    return TreeAssignment(leaf, depth)


# --- the aeon proximity tree ----------------------------------------------------------------


def proximity_assignment(
    X: np.ndarray, y: np.ndarray, min_samples_split: int, random_state: int
) -> TreeAssignment:
    """Leaf and depth of each training series in an aeon ``ProximityTree``.

    The tree does not expose them, so each series is routed as ``ProximityTree`` routes it, and the
    leaves it reaches are numbered. This reads private attributes of aeon, which a test pins.
    aeon splits a node only if it has *more* series than its ``min_samples_split``.
    """
    tree = ProximityTree(min_samples_split=min_samples_split - 1, random_state=random_state).fit(
        X, y
    )
    series3d = X[:, None, :]  # aeon works on (n, channels, T) once fitted
    derivatives = tree._get_derivatives(series3d)
    ids: dict[int, int] = {}
    leaf, depth = np.empty(len(y), dtype=int), np.empty(len(y), dtype=int)
    for i in range(len(y)):
        node, level = tree._root, 0
        while not node.is_leaf:
            exemplars, name, params = node.splitter
            if name in DERIVATIVE_METHODS:  # the splitter compares slopes with the plain distance
                series, method = derivatives[i], DERIVATIVE_METHODS[name]
            else:
                series, method = series3d[i], name
            nearest = min(
                exemplars,
                key=lambda c: elastic_distance(series, exemplars[c], method=method, **params),
            )
            node, level = node.children[nearest], level + 1
        leaf[i], depth[i] = ids.setdefault(id(node), len(ids)), level
    return TreeAssignment(leaf, depth)


# --- measures -------------------------------------------------------------------------------


def pruned_min_split(n: int) -> int:
    return max(PRUNE_FLOOR, int(np.ceil(PRUNE_FRACTION * n)))


class TemporalTreeSuite:
    """Grows the unpruned and the pruned tree of one kind once, for the four measures that read them."""

    def __init__(self, kind: str, random_state: int = 0):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {tuple(KINDS)}, got {kind!r}")
        self.kind = kind
        self.random_state = random_state
        self._inputs: tuple[np.ndarray, np.ndarray] | None = None
        self._trees: dict[str, TreeAssignment] = {}

    def _grow(self, X: np.ndarray, y: np.ndarray, min_samples_split: int) -> TreeAssignment:
        if self.kind == "proximity":
            return proximity_assignment(X, y, min_samples_split, self.random_state)
        candidates = shapelet_candidates() if self.kind == "shapelet" else interval_candidates()
        return grow_tree(X, y, candidates, min_samples_split, self.random_state)

    def tree(self, X: np.ndarray, y: np.ndarray, pruned: bool) -> TreeAssignment:
        if self._inputs is None or self._inputs[0] is not X or self._inputs[1] is not y:
            self._inputs, self._trees = (X, y), {}
        key = "pruned" if pruned else "unpruned"
        if key not in self._trees:
            self._trees[key] = self._grow(
                X, y, pruned_min_split(len(y)) if pruned else UNPRUNED_MIN_SPLIT
            )
        return self._trees[key]


class TemporalTreeMeasure(BaseTSMeasure):
    """One of DS, DCP, TD_P, TD_U read from a temporal tree, in sample."""

    axis = "transformed"

    def __init__(self, code: str, suite: TemporalTreeSuite):
        if code not in CODES:
            raise ValueError(f"code must be one of {CODES}, got {code!r}")
        self.code = code
        self.suite = suite
        self.name = f"{code}_{KINDS[suite.kind]}"

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        if self.code == "DS":
            return disjunct_size(self.suite.tree(X, y, pruned=False))
        if self.code == "TD_U":
            return tree_depth(self.suite.tree(X, y, pruned=False))
        pruned = self.suite.tree(X, y, pruned=True)
        return disjunct_class_percentage(pruned, y) if self.code == "DCP" else tree_depth(pruned)


def temporal_tree_measures(
    kinds: tuple[str, ...] = tuple(KINDS), random_state: int = 0
) -> list[TemporalTreeMeasure]:
    """DS, DCP, TD_P and TD_U on each kind of tree: ``DS_STree``, ``TD_P_PTree``, ..."""
    suites = [TemporalTreeSuite(kind, random_state) for kind in kinds]
    return [TemporalTreeMeasure(code, suite) for suite in suites for code in CODES]

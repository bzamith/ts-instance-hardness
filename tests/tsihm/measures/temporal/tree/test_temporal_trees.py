import numpy as np
import pytest
from aeon.classification.distance_based import ProximityTree
from sklearn.tree import DecisionTreeClassifier

from tsihm.measures import default_measures
from tsihm.measures.classic import trees as sklearn_trees
from tsihm.measures.temporal import temporal_tree_measures
from tsihm.measures.temporal.tree import temporal_trees
from tsihm.measures.temporal.tree.temporal_trees import (
    TemporalTreeMeasure,
    TemporalTreeSuite,
    TreeAssignment,
    best_split,
    disjunct_class_percentage,
    disjunct_size,
    grow_tree,
    interval_candidates,
    proximity_assignment,
    pruned_min_split,
    shapelet_candidates,
    tree_depth,
)


def assignment_of(tree, F):
    leaf = tree.apply(F)
    depth = np.asarray(tree.decision_path(F).sum(axis=1)).ravel() - 1
    return TreeAssignment(leaf, depth)


# --- the formulas are the classical ones --------------------------------------------------


def test_measures_from_an_assignment_equal_the_sklearn_implementations(noisy_labels):
    X, y, _ = noisy_labels
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    assignment = assignment_of(tree, X)
    np.testing.assert_allclose(disjunct_size(assignment), sklearn_trees.disjunct_size(tree, X))
    np.testing.assert_allclose(
        disjunct_class_percentage(assignment, y),
        sklearn_trees.disjunct_class_percentage(tree, X, y),
    )
    np.testing.assert_allclose(tree_depth(assignment), sklearn_trees.tree_depth(tree, X))


def test_a_tree_of_one_leaf_has_zero_depth_everywhere():
    assignment = TreeAssignment(np.zeros(5, int), np.zeros(5, int))
    assert tree_depth(assignment).tolist() == [0.0] * 5
    assert disjunct_size(assignment).tolist() == [0.0] * 5


# --- the split search ---------------------------------------------------------------------


def test_best_split_finds_the_separating_column_and_a_threshold_between_the_classes():
    rng = np.random.default_rng(0)
    informative = np.concatenate([rng.uniform(0, 1, 10), rng.uniform(2, 3, 10)])
    noise = rng.uniform(size=20)
    onehot = np.eye(2)[np.repeat([0, 1], 10)]
    column, threshold, gain = best_split(np.column_stack([noise, informative]), onehot)
    assert column == 1 and 1 <= threshold <= 2 and gain == pytest.approx(0.5)


def test_best_split_gives_up_when_no_column_separates():
    assert best_split(np.ones((6, 2)), np.eye(2)[[0, 1, 0, 1, 0, 1]]) is None


# --- grown trees --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "candidates", [shapelet_candidates(), interval_candidates()], ids=["shapelet", "interval"]
)
def test_a_grown_tree_is_deterministic_and_covers_every_series(noisy_labels, candidates):
    X, y, _ = noisy_labels
    a = grow_tree(X, y, candidates, 2, random_state=1)
    b = grow_tree(X, y, candidates, 2, random_state=1)
    np.testing.assert_array_equal(a.leaf, b.leaf)
    assert (
        len(a.leaf) == len(y) and a.depth.min() >= 0 and a.leaf.max() + 1 == len(np.unique(a.leaf))
    )


def test_an_unpruned_tree_is_pure_unless_series_cannot_be_told_apart(noisy_labels):
    X, y, _ = noisy_labels
    assignment = grow_tree(X, y, interval_candidates(), 2, random_state=0)
    impure = sum(
        len(np.unique(y[assignment.leaf == leaf])) > 1 for leaf in np.unique(assignment.leaf)
    )
    assert impure <= 1


def test_pruning_gives_a_shallower_tree(noisy_labels):
    X, y, _ = noisy_labels
    full = grow_tree(X, y, shapelet_candidates(), 2, 0)
    pruned = grow_tree(X, y, shapelet_candidates(), pruned_min_split(len(y)), 0)
    assert pruned.depth.max() <= full.depth.max() and len(np.unique(pruned.leaf)) <= len(
        np.unique(full.leaf)
    )


def test_one_shapelet_separates_two_classes_in_a_single_test():
    rng = np.random.default_rng(0)
    motif = np.sin(np.linspace(0, 6, 15))
    X = rng.normal(0, 0.1, (40, 80))
    y = np.repeat([0, 1], 20)
    for i in range(20, 40):
        start = rng.integers(0, 60)
        X[i, start : start + 15] += 3 * motif
    assignment = grow_tree(
        X, y, shapelet_candidates(n_candidates=30, length_fractions=(0.19,)), 2, 0
    )
    assert assignment.depth.max() <= 2
    assert all(
        len(np.unique(y[assignment.leaf == leaf])) == 1 for leaf in np.unique(assignment.leaf)
    )


def test_a_shapelet_never_isolates_the_series_it_was_cut_from(noisy_labels):
    X, _, _ = noisy_labels
    columns = shapelet_candidates(n_candidates=6)(X, np.random.default_rng(0))
    assert (columns > 0).all()


# --- the proximity tree -------------------------------------------------------------------


def test_the_routing_reproduces_aeon_s_own_predictions(noisy_labels):
    """The traversal reads private attributes of aeon: it must agree with ``predict_proba``."""

    X, y, _ = noisy_labels
    tree = ProximityTree(min_samples_split=1, random_state=0).fit(X, y)
    assignment = proximity_assignment(X, y, 2, 0)
    by_leaf = {}
    for leaf, proba in zip(assignment.leaf, tree.predict_proba(X), strict=True):
        by_leaf.setdefault(leaf, proba)
        np.testing.assert_allclose(proba, by_leaf[leaf])  # one distribution per leaf
    assert assignment.depth.max() >= 1 and len(by_leaf) == len(np.unique(assignment.leaf))


def test_proximity_pruning_is_shallower(noisy_labels):
    X, y, _ = noisy_labels
    full = proximity_assignment(X, y, 2, 0)
    pruned = proximity_assignment(X, y, pruned_min_split(len(y)), 0)
    assert pruned.depth.max() <= full.depth.max()


# --- the measures -------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["shapelet", "interval", "proximity"])
def test_each_kind_gives_four_bounded_measures_that_share_one_pair_of_trees(
    noisy_labels, kind, monkeypatch
):
    grown = []
    original = temporal_trees.TemporalTreeSuite._grow
    monkeypatch.setattr(
        temporal_trees.TemporalTreeSuite,
        "_grow",
        lambda self, X, y, mss: grown.append(mss) or original(self, X, y, mss),
    )
    X, y, _ = noisy_labels
    measures = temporal_tree_measures((kind,))
    suffix = {"shapelet": "STree", "interval": "ITree", "proximity": "PTree"}[kind]
    assert [m.name for m in measures] == [f"{c}_{suffix}" for c in ("DS", "DCP", "TD_P", "TD_U")]
    for measure in measures:
        score = measure.score(X, y)
        assert np.isfinite(score).all() and score.min() >= -1e-9 and score.max() <= 1 + 1e-9
    assert len(grown) == 2  # one unpruned and one pruned tree for the four measures


def test_the_names_do_not_collide_with_the_other_tree_measures():
    names = [m.name for m in default_measures()]
    assert len(names) == len(set(names))
    assert {"DS_STree", "DCP_ITree", "TD_P_PTree", "TD_U_STree"} <= set(names)


def test_unknown_kind_and_code_are_rejected():
    with pytest.raises(ValueError):
        TemporalTreeSuite("fourier")
    with pytest.raises(ValueError):
        TemporalTreeMeasure("F1", TemporalTreeSuite("shapelet"))

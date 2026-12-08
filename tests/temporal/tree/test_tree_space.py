import numpy as np
import pytest

from helpers import flipped_vs_rest
from tsihm.measures.temporal import tree_space_measures
from tsihm.measures.temporal.model.shapelet_conflict import discover_shapelets
from tsihm.measures.temporal.tree import tree_space
from tsihm.measures.temporal.tree.tree_space import (
    TreeSpaceSuite,
    interval_features,
    shapelet_features,
)


def test_interval_features_have_the_expected_shape_and_slope(clean):
    X, _ = clean
    features = interval_features(X, 7, np.random.default_rng(0))
    assert features.shape == (len(X), 21)
    ramp = np.tile(np.arange(30.0), (2, 1))
    slope = interval_features(ramp, 1, np.random.default_rng(0))[:, 2]
    np.testing.assert_allclose(slope, 1.0)


def test_shapelet_features_do_not_isolate_a_series_by_its_own_subsequence(noisy_labels):
    X, y, _ = noisy_labels
    features = shapelet_features(X, y, random_state=0)
    bank = discover_shapelets(X, y, 50, 10, random_state=0)
    assert features.shape == (len(y), len(bank.shapelets))
    assert (features > 0).all()  # a zero would be a series matching the shapelet it was cut from


@pytest.mark.parametrize("space", ["shapelet", "interval", "catch22", "minirocket"])
def test_tree_measures_on_each_space_are_bounded(noisy_labels, space):
    X, y, _ = noisy_labels
    measures = tree_space_measures([space])
    assert [m.name for m in measures] == [f"{c}_{space}" for c in ("DS", "DCP", "TD_P", "TD_U")]
    for measure in measures:
        score = measure.score(X, y)
        assert np.isfinite(score).all() and score.min() >= -1e-9 and score.max() <= 1 + 1e-9


def test_the_four_measures_of_a_space_share_one_feature_extraction(noisy_labels, monkeypatch):
    calls = []
    original = tree_space.tree_space_features
    monkeypatch.setattr(
        tree_space, "tree_space_features", lambda *a, **k: calls.append(1) or original(*a, **k)
    )
    X, y, _ = noisy_labels
    for measure in tree_space_measures(["catch22"]):
        measure.score(X, y)
    assert len(calls) == 1


def test_a_series_in_an_impure_leaf_scores_higher_on_dcp(noisy_labels):
    X, y, flipped = noisy_labels
    dcp = next(m for m in tree_space_measures(["catch22"]) if m.code == "DCP")
    hard, easy = flipped_vs_rest(dcp.score(X, y), y, flipped)
    assert hard > easy


def test_unknown_space_is_rejected():
    with pytest.raises(ValueError):
        TreeSpaceSuite("fourier")

import numpy as np
import pytest

from tsihm.distances import DistanceCache
from tsihm.measures.temporal import (
    BadHubness,
    DistanceDisagreement,
    IntraclassElasticity,
    bad_hubness_score,
    distance_disagreement_score,
    intraclass_elasticity,
)
from tsihm.measures.temporal.neighborhood.distance_disagree import _disagreement_from_choices


def test_dds_is_zero_when_metrics_agree_and_one_when_they_split():
    assert _disagreement_from_choices(np.array([[3], [3], [3], [3]]))[0] == 0
    assert _disagreement_from_choices(np.array([[1], [2], [3], [4]]))[0] == 1
    assert _disagreement_from_choices(np.array([[1], [1], [3], [4]]))[0] == pytest.approx(2 / 3)


def test_dds_needs_two_metrics():
    with pytest.raises(ValueError):
        DistanceDisagreement(metrics=("dtw",))


def test_dds_batch_matches_single_instance(clean):
    X, y = clean
    batch = DistanceDisagreement().score(X, y, DistanceCache(X))
    for i in (0, 7, 31):
        keep = np.arange(len(y)) != i
        assert distance_disagreement_score(X[i], X[keep], y[keep], label=y[i]) == pytest.approx(
            batch[i]
        )


def test_elasticity_of_a_pure_phase_shift_is_high():
    t = np.linspace(0, 4 * np.pi, 80)
    x, shifted = np.sin(t), np.sin(t - 0.8)
    assert intraclass_elasticity(x, shifted[None]) > 0.5


def test_elasticity_of_identical_series_is_zero():
    x = np.sin(np.linspace(0, 6, 40))
    assert intraclass_elasticity(x, x[None].copy()) == 0.0


def test_elasticity_batch_matches_single_instance(clean):
    X, y = clean
    batch = IntraclassElasticity().score(X, y, DistanceCache(X))
    i = 3
    same = np.flatnonzero((y == y[i]) & (np.arange(len(y)) != i))
    assert intraclass_elasticity(X[i], X[same]) == pytest.approx(batch[i])
    assert ((batch >= 0) & (batch <= 1)).all()


def test_hubness_counts_neighbour_lists():
    knn = np.array([[1, 2], [0, 2], [3, 0], [2, 0]])  # instance 2 is listed by 0, 1, 3
    y = np.array([0, 0, 1, 1])
    # 2 is listed by 0 (other), 1 (other), 3 (same): N- = 2, N+ = 1
    assert bad_hubness_score(2, knn, y) == pytest.approx(2 / 3, rel=1e-6)
    # 3 is listed only by 2, same class
    assert bad_hubness_score(3, knn, y) == pytest.approx(0.0)


def test_hubness_of_an_unlisted_instance_is_zero():
    knn = np.array([[1], [0], [0]])
    assert bad_hubness_score(2, knn, np.array([0, 0, 1])) == 0.0


def test_hubness_scores_in_unit_interval(noisy_labels):
    X, y, _ = noisy_labels
    score = BadHubness(k=5).score(X, y, DistanceCache(X))
    assert ((score >= 0) & (score <= 1)).all()

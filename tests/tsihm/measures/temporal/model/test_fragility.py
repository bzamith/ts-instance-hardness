import numpy as np

from tsihm.measures.temporal import (
    LinearSimplificationFragility,
    linear_simplification_fragility,
)
from tsihm.measures.temporal.model.fragility import rdp_indices, simplify


def test_rdp_keeps_endpoints_and_respects_the_tolerance():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=80))
    for tolerance in (0.1, 0.5, 2.0):
        kept = rdp_indices(x, tolerance)
        assert kept[0] == 0 and kept[-1] == 79
        assert np.abs(simplify(x, tolerance) - x).max() <= tolerance + 1e-9


def test_rdp_reduces_a_line_to_its_endpoints():
    assert rdp_indices(np.linspace(0, 5, 30), 1e-6).tolist() == [0, 29]


def test_fragility_returns_the_first_epsilon_that_flips_the_prediction():
    x = np.sin(2 * np.pi * 6 * np.linspace(0, 1, 100))

    def classifier(batch):  # class 1 while the series still bends at many points
        return (np.abs(np.diff(batch, 2, axis=1)) > 1e-9).sum(axis=1) > 60

    epsilons = np.linspace(0.01, 0.5, 20)
    found = linear_simplification_fragility(x, classifier, epsilons)
    assert epsilons[0] < found <= epsilons[-1]
    # a flip at `found` means no smaller epsilon of the grid flipped it
    smaller = epsilons[epsilons < found]
    assert all(
        linear_simplification_fragility(x, classifier, smaller[: i + 1]) == np.inf
        for i in range(len(smaller))
    )


def test_fragility_is_infinite_for_a_constant_classifier():
    x = np.sin(np.linspace(0, 6, 50))
    assert np.isinf(linear_simplification_fragility(x, lambda b: np.zeros(len(b), int)))


def test_ors_scores_are_hardness_in_unit_interval(clean):
    X, y = clean
    measure = LinearSimplificationFragility(n_splits=3)
    score = measure.score(X, y)
    assert ((score >= 0) & (score <= 1)).all()

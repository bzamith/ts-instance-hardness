import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from tsihm.measures.temporal import PerturbationSensitivity
from tsihm.measures.temporal.model.perturbation import perturb, time_warp


def test_time_warp_keeps_length_endpoints_and_is_reproducible():
    x = np.sin(np.linspace(0, 6, 60))
    a = time_warp(x, np.random.default_rng(0), 0.05)
    b = time_warp(x, np.random.default_rng(0), 0.05)
    assert a.shape == x.shape and a[0] == pytest.approx(x[0]) and a[-1] == pytest.approx(x[-1])
    np.testing.assert_array_equal(a, b)


def test_zero_strength_perturbation_returns_the_series():
    x = np.sin(np.linspace(0, 6, 40))
    copies = perturb(x, np.random.default_rng(0), 3, jitter=0.0, warp=0.0)
    np.testing.assert_allclose(copies, np.tile(x, (3, 1)), atol=1e-12)


def test_psi_is_zero_for_an_anchor_insensitive_to_perturbation(clean):
    class Constant(DummyClassifier):
        def fit(self, X, y):
            super().fit(np.zeros((len(y), 1)), y)
            return self

        def predict_proba(self, X):
            return super().predict_proba(np.zeros((len(X), 1)))

    X, y = clean
    score = PerturbationSensitivity(
        anchor_factory=lambda: Constant(strategy="prior"), n_perturbations=4
    ).score(X, y)
    np.testing.assert_allclose(score, 0.0, atol=1e-12)


def test_psi_with_a_real_anchor_is_finite_and_nonnegative(noisy_labels):
    X, y, _ = noisy_labels
    score = PerturbationSensitivity(n_perturbations=5, n_splits=3).score(X, y)
    assert np.isfinite(score).all() and (score >= 0).all() and score.max() > 0

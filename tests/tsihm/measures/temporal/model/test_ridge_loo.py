import numpy as np
from sklearn.linear_model import Ridge

from helpers import flipped_vs_rest
from tsihm.measures.temporal import RidgeLeaveOneOut
from tsihm.measures.temporal.model.ridge_loo import INTERCEPT_WEIGHT, loo_ridge_scores


def test_closed_form_loo_equals_refitting_without_each_series():
    rng = np.random.default_rng(0)
    F = rng.normal(size=(15, 6))
    y = np.array([0, 1, 2] * 5)
    scale = (F**2).sum(axis=1).mean()
    augmented = np.hstack([F, np.full((15, 1), np.sqrt(INTERCEPT_WEIGHT * scale))])
    targets = np.eye(3)[y]
    expected = np.zeros((15, 3))
    for i in range(15):
        keep = np.arange(15) != i
        model = Ridge(alpha=scale, fit_intercept=False).fit(augmented[keep], targets[keep])
        expected[i] = model.predict(augmented[i : i + 1])[0]
    np.testing.assert_allclose(loo_ridge_scores(F, y, lam_scale=1.0), expected, atol=1e-6)


def test_ridge_loo_flags_flipped_labels(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(RidgeLeaveOneOut(n_kernels=1008).score(X, y), y, flipped)
    assert hard > easy

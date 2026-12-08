import numpy as np
import torch
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV

from tsihm.pool.deep import FCNClassifier


def test_probabilities_are_a_distribution_and_a_clear_signal_is_learned(clean):
    X, y = clean
    model = FCNClassifier(width=8, epochs=20, random_state=0).fit(X, y)
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert (model.predict(X) == y).mean() > 0.9


def test_training_is_reproducible_and_leaves_the_global_rng_alone(clean):
    X, y = clean
    torch.manual_seed(7)
    before = torch.rand(1)
    torch.manual_seed(7)
    a = FCNClassifier(width=8, epochs=3, random_state=1).fit(X, y).predict_proba(X)
    after = torch.rand(1)
    b = FCNClassifier(width=8, epochs=3, random_state=1).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(a, b)
    assert torch.equal(before, after)


def test_it_can_be_cloned_and_calibrated(clean):
    X, y = clean
    model = CalibratedClassifierCV(FCNClassifier(width=8, epochs=3), cv=3, ensemble=False)
    proba = clone(model).fit(X, y).predict_proba(X)
    assert proba.shape == (len(y), 2)

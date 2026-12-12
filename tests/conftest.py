import warnings

import numpy as np
import pytest

from tsihm.pool import cross_val_pool_probabilities
from tsihm.pool.classifiers import fast_pool

warnings.filterwarnings("ignore")


def make_dataset(n_per_class=30, length=48, noise=0.5, n_flipped=0, seed=0):
    """Two classes of noisy sinusoids that differ in frequency and phase jitter."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, length)
    y = np.repeat([0, 1], n_per_class)
    X = np.array(
        [
            np.sin(2 * np.pi * (2 + 2 * c) * t + rng.uniform(0, 0.6)) + rng.normal(0, noise, length)
            for c in y
        ]
    )
    X = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    flipped = rng.choice(len(y), n_flipped, replace=False)
    y_observed = y.copy()
    y_observed[flipped] = 1 - y_observed[flipped]
    return X, y_observed, flipped


@pytest.fixture(scope="session")
def clean():
    X, y, _ = make_dataset(noise=0.8)
    return X, y


@pytest.fixture(scope="session")
def noisy_labels():
    return make_dataset(n_flipped=6, noise=0.5, seed=1)


@pytest.fixture(scope="session")
def predictions(noisy_labels):
    """Out-of-fold probabilities of the three-member pool on the noisy-label dataset."""
    X, y, _ = noisy_labels
    return cross_val_pool_probabilities(X, y, fast_pool(0), cv=3, random_state=0)

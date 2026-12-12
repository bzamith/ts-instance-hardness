import numpy as np
import torch

from helpers import flipped_vs_rest
from tsihm.measures.temporal import LatentOutlierScore
from tsihm.measures.temporal.outlier.autoencoder_ios import fit_autoencoder, latent_outlier_score


def test_autoencoder_scores_an_atypical_series_higher():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 40)
    train = np.sin(2 * np.pi * 2 * t) + rng.normal(0, 0.05, (40, 40))
    model = fit_autoencoder(train, latent_dim=4, epochs=150)
    typical = latent_outlier_score(np.sin(2 * np.pi * 2 * t), model)
    odd = latent_outlier_score(rng.normal(size=40), model)
    assert odd > 5 * typical


def test_autoencoder_training_is_reproducible_and_leaves_global_rng_alone():
    X = np.random.default_rng(0).normal(size=(20, 16))
    torch.manual_seed(123)
    expected = torch.rand(1).item()
    torch.manual_seed(123)
    a = fit_autoencoder(X, epochs=5, seed=7)
    assert torch.rand(1).item() == expected
    b = fit_autoencoder(X, epochs=5, seed=7)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb)


def test_ios_scores_flipped_labels_higher(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(LatentOutlierScore(epochs=100, n_splits=3).score(X, y), y, flipped)
    assert hard > easy

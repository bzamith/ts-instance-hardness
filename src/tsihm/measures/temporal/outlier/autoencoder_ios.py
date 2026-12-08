r"""Latent outlierness from a class autoencoder (:math:`IOS_{AE}`).

An autoencoder is trained only on series of one class; the reconstruction error of a series under
the autoencoder of *its own* class says how atypical it is for that class:

.. math::
    IOS_{AE}(x) = \lVert x - AE_{y(x)}(x) \rVert_2^2

At the dataset level the error of each series comes from an autoencoder fitted on the training
folds of a stratified cross-validation, so a series is never reconstructed by a network that has
seen it.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn

from ....distances import DistanceCache
from ...base import BaseTSMeasure


class SeriesAutoencoder(nn.Module):
    """Fully connected autoencoder with a bottleneck of ``latent_dim`` units."""

    def __init__(self, length: int, latent_dim: int = 8, hidden: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(length, hidden), nn.ReLU(), nn.Linear(hidden, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(), nn.Linear(hidden, length)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def fit_autoencoder(
    X: np.ndarray,
    latent_dim: int = 8,
    hidden: int = 64,
    epochs: int = 200,
    learning_rate: float = 1e-2,
    seed: int = 0,
) -> SeriesAutoencoder:
    """Train an autoencoder on ``X`` (full batch, Adam, MSE); leaves the global RNG untouched."""
    data = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = SeriesAutoencoder(data.shape[1], latent_dim, hidden)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(data), data)
            loss.backward()
            optimizer.step()
    return model.eval()


def reconstruction_errors(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Squared L2 reconstruction error of each series, shape ``(n,)``."""
    data = torch.as_tensor(np.atleast_2d(X), dtype=torch.float32)
    with torch.no_grad():
        return ((model(data) - data) ** 2).sum(dim=1).numpy().astype(float)


def latent_outlier_score(x: np.ndarray, autoencoder_model: nn.Module) -> float:
    """Squared reconstruction error of ``x`` under an autoencoder of its class."""
    return float(reconstruction_errors(autoencoder_model, x)[0])


class LatentOutlierScore(BaseTSMeasure):
    """Dataset-level :math:`IOS_{AE}`, cross-fitted."""

    name = "IOS_AE"
    axis = "transformed"

    def __init__(
        self,
        latent_dim: int = 8,
        hidden: int = 64,
        epochs: int = 200,
        n_splits: int = 5,
        random_state: int = 0,
    ):
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.epochs = epochs
        self.n_splits = n_splits
        self.random_state = random_state

    def score(self, X, y, cache: DistanceCache | None = None) -> np.ndarray:
        errors = np.empty(len(y))
        folds = StratifiedKFold(self.n_splits, shuffle=True, random_state=self.random_state)
        for train, test in folds.split(X, y):
            for c in np.unique(y[test]):
                members = train[y[train] == c]
                model = fit_autoencoder(
                    X[members], self.latent_dim, self.hidden, self.epochs, seed=self.random_state
                )
                held_out = test[y[test] == c]
                errors[held_out] = reconstruction_errors(model, X[held_out])
        return errors

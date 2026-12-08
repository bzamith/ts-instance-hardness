"""A fully convolutional network, the deep-learning member of the pool.

aeon's deep classifiers need TensorFlow; the autoencoder of :mod:`tsihm.measures` already uses
PyTorch, so the network is written in it. The architecture is the FCN baseline of Wang, Yan & Oates
(2017): three convolutional blocks with batch normalisation and ReLU, global average pooling and a
linear layer. Widths are smaller than in the paper (the pool trains it ``cv * 4`` times per dataset)
and the number of epochs is fixed rather than tuned.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from torch import nn

KERNEL_SIZES = (8, 5, 3)


def _block(inputs: int, outputs: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(inputs, outputs, kernel, padding="same"),
        nn.BatchNorm1d(outputs),
        nn.ReLU(),
    )


class _FCN(nn.Module):
    def __init__(self, n_classes: int, width: int):
        super().__init__()
        widths = (width, 2 * width, width)
        self.blocks = nn.Sequential(
            _block(1, widths[0], KERNEL_SIZES[0]),
            _block(widths[0], widths[1], KERNEL_SIZES[1]),
            _block(widths[1], widths[2], KERNEL_SIZES[2]),
        )
        self.head = nn.Linear(widths[2], n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(x.unsqueeze(1)).mean(dim=2))


class FCNClassifier(ClassifierMixin, BaseEstimator):
    """Fully convolutional network with sklearn's interface; series of equal length, shape ``(n, T)``."""

    def __init__(
        self,
        width: int = 32,
        epochs: int = 50,
        batch_size: int = 16,
        learning_rate: float = 1e-3,
        random_state: int = 0,
    ):
        self.width = width
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        data = torch.as_tensor(X)
        target = torch.as_tensor(encoded, dtype=torch.long)
        with torch.random.fork_rng():
            torch.manual_seed(self.random_state)
            self.network_ = _FCN(len(self.classes_), self.width)
            optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.learning_rate)
            loss = nn.CrossEntropyLoss()
            self.network_.train()
            for _ in range(self.epochs):
                for batch in torch.randperm(len(data)).split(self.batch_size):
                    if len(batch) < 2:  # batch norm needs more than one series
                        continue
                    optimizer.zero_grad()
                    loss(self.network_(data[batch]), target[batch]).backward()
                    optimizer.step()
        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "network_")
        self.network_.eval()
        with torch.no_grad():
            logits = self.network_(torch.as_tensor(np.asarray(X, dtype=np.float32)))
        return torch.softmax(logits, dim=1).numpy().astype(float)

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

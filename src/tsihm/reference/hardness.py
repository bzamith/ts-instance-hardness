r"""The model-based references the cheap measures are scored against.

Torquette et al. (2024) define the hardness of an instance by a pool :math:`\mathcal{L}`:

.. math::
    IH_{\mathcal{L}}(x_i, y_i) = 1 - \frac{1}{|\mathcal{L}|} \sum_{j} P_j(y_i \mid x_i)

with :math:`P_j` the out-of-fold probability member ``j`` gives the true class. A high value says
the pool failed on the instance, not why: label noise, a genuine class boundary and a blind spot
shared by every member all produce it.

Two references are provided. ``probability`` is the equation above and is the primary one, since
it keeps the confidence of the models. ``error`` is the share of members that misclassify the
instance (Smith et al., 2014), a coarser view that does not depend on how well calibrated the
probabilities are; conclusions that hold only for one of them are fragile.
"""

from __future__ import annotations

import numpy as np

from ..pool import OutOfFoldProbabilities

REFERENCES: tuple[str, ...] = ("probability", "error")


def reference_hardness(y: np.ndarray, predictions: OutOfFoldProbabilities) -> dict[str, np.ndarray]:
    """Every reference of :data:`REFERENCES` from one set of out-of-fold predictions."""
    y = np.asarray(y)
    true_class = np.searchsorted(predictions.classes, y)
    on_true = predictions.values[:, np.arange(len(y)), true_class]  # (n_models, n)
    return {
        "probability": 1.0 - on_true.mean(axis=0),
        "error": (predictions.predictions() != y[None, :]).mean(axis=0),
    }

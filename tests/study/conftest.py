import numpy as np
import pytest

from tsihm.data import TimeSeriesDataset


@pytest.fixture
def toy(noisy_labels):
    """The noisy-label dataset of the suite as a ``TimeSeriesDataset``."""
    X, y, _ = noisy_labels
    return TimeSeriesDataset("toy", X, y, np.array([0, 1]))

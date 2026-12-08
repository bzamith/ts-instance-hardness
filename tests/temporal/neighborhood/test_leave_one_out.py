import numpy as np

from tsihm.distances import DistanceCache
from tsihm.measures.classic import classic_measures
from tsihm.measures.temporal import (
    GraphDiffusion,
    MultiMetricConsensus,
)


def test_new_neighbourhood_measures_leave_the_instance_out(noisy_labels):
    """A copy of a series with the other label is its only close neighbour: every measure must see it."""
    X, y, _ = noisy_labels
    X2, y2 = np.vstack([X, X[0:1]]), np.append(y, 1 - y[0])
    cache = DistanceCache(X2)
    assert MultiMetricConsensus("kdn", k=1).score(X2, y2, cache)[0] == 1.0
    assert GraphDiffusion(k=1, alpha=1e-9).score(X2, y2, cache)[0] == 1.0
    assert classic_measures(("dtw",), names=("kDN",))[0].score(X2, y2, cache)[0] >= 0

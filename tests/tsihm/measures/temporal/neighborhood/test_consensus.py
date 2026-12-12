import numpy as np
import pytest

from helpers import flipped_vs_rest
from tsihm.distances import DistanceCache
from tsihm.measures.classic import neighbors
from tsihm.measures.temporal import MultiMetricConsensus


def test_consensus_is_the_mean_of_the_single_metric_scores(clean):
    X, y = clean
    cache = DistanceCache(X)
    metrics = ("euclidean", "dtw", "sbd")
    expected = np.mean([neighbors.lsc(cache.matrix(m), y) for m in metrics], axis=0)
    np.testing.assert_allclose(MultiMetricConsensus("lsc", metrics).score(X, y, cache), expected)
    assert MultiMetricConsensus("kdn").name == "Consensus_kDN"
    with pytest.raises(ValueError):
        MultiMetricConsensus("nope")


def test_consensus_flags_flipped_labels(noisy_labels):
    X, y, flipped = noisy_labels
    hard, easy = flipped_vs_rest(MultiMetricConsensus("lsc").score(X, y), y, flipped)
    assert hard > easy

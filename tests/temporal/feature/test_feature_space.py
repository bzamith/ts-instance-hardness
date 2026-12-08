import numpy as np

from tsihm.measures.temporal import FeatureSpaceHardness


def test_feature_space_scores_flipped_labels_higher(noisy_labels):
    X, y, flipped = noisy_labels
    score = FeatureSpaceHardness("kDN").score(X, y)
    rest = np.setdiff1d(np.arange(len(y)), flipped)
    assert score[flipped].mean() > score[rest].mean()

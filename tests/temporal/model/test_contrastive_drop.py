import numpy as np

from helpers import BlindAnchor
from tsihm.measures.temporal import ContrastiveDrop


def test_contrastive_drop_is_neutral_for_a_blind_anchor(clean):
    X, y = clean
    score = ContrastiveDrop(anchor_factory=BlindAnchor, n_splits=3).score(X, y)
    np.testing.assert_allclose(score, 0.5)


def test_contrastive_drop_is_bounded(noisy_labels):
    X, y, _ = noisy_labels
    score = ContrastiveDrop(n_splits=3).score(X, y)
    assert ((score >= 0) & (score <= 1)).all() and score.std() > 0

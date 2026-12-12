import numpy as np
import pytest

from helpers import BlindAnchor, ToyAnchor
from tsihm.measures.temporal import SaliencyEntropy
from tsihm.measures.temporal.model.saliency import normalized_entropy, occlude


def test_occlusion_replaces_a_stretch_by_the_line_between_its_neighbours():
    x = np.array([0.0, 1.0, 9.0, 9.0, 4.0, 5.0])
    np.testing.assert_allclose(occlude(x, 2, 4), [0, 1, 2, 3, 4, 5])


def test_saliency_entropy_extremes():
    concentrated = np.array([[0.0, 0.0, 1.0, 0.0]])
    spread = np.array([[0.25, 0.25, 0.25, 0.25]])
    nothing = np.zeros((1, 4))
    assert normalized_entropy(concentrated)[0] == pytest.approx(0.0)
    assert normalized_entropy(spread)[0] == pytest.approx(1.0)
    assert normalized_entropy(nothing)[0] == pytest.approx(1.0)  # no evidence = fully diffuse


def test_saliency_is_low_for_a_localised_decision_and_maximal_for_a_blind_anchor(clean):
    X, y = clean
    localised = SaliencyEntropy(
        anchor_factory=lambda: ToyAnchor(slice(0, 6)), n_windows=8, n_splits=3
    )
    assert localised.score(X, y).mean() < 0.5
    blind = SaliencyEntropy(anchor_factory=BlindAnchor, n_windows=8, n_splits=3)
    np.testing.assert_allclose(blind.score(X, y), 1.0)

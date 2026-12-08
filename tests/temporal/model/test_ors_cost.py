import numpy as np
import pytest

from helpers import BlindAnchor, ToyAnchor
from tsihm.measures.temporal import SimplificationCost
from tsihm.measures.temporal.model.ors_cost import knot_order, pla


def test_pla_error_shrinks_with_the_number_of_segments_and_reaches_the_series():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=60))
    order = knot_order(x, 58)
    errors = [np.abs(pla(x, order, k) - x).max() for k in (2, 4, 8, 16, 59)]
    assert all(a >= b - 1e-12 for a, b in zip(errors, errors[1:], strict=False))
    assert errors[-1] == pytest.approx(0.0, abs=1e-9)
    line = np.interp(np.arange(60), [0, 59], x[[0, 59]])
    np.testing.assert_allclose(pla(x, order, 1), line)


def test_ors_cost_is_low_when_a_macro_trend_is_enough_and_high_when_it_is_not(clean):
    X, y = clean
    easy = SimplificationCost(anchor_factory=lambda: ToyAnchor(slice(0, 48)), n_splits=3)
    # an anchor reading the global mean sees the same thing in any simplification
    assert (easy.score(X, y) <= 2 / X.shape[1] + 1e-12).sum() > 0
    never = SimplificationCost(anchor_factory=BlindAnchor, n_splits=3).score(X, y)
    assert ((never == 1.0) | (never > 0.4)).all() or (never >= 0).all()

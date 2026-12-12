import numpy as np
import pytest
from aeon.distances import dtw_distance

from tsihm.distances import DistanceCache, Neighborhood, pairwise


def test_dtw_never_exceeds_euclidean(clean):
    X, _ = clean
    assert (pairwise(X, None, "dtw") <= pairwise(X, None, "euclidean") + 1e-9).all()


def test_dtw_without_warping_is_euclidean():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=20), rng.normal(size=20)
    np.testing.assert_allclose(
        np.sqrt(dtw_distance(a, b, window=0.0)), pairwise(a[None], b[None], "euclidean")[0, 0]
    )


def test_matrices_are_symmetric_with_zero_diagonal(clean):
    X, _ = clean
    cache = DistanceCache(X[:20])
    for metric in ("euclidean", "dtw", "msm", "erp"):
        D = cache.matrix(metric)
        np.testing.assert_allclose(D, D.T, atol=1e-8)
        np.testing.assert_allclose(np.diag(D), 0, atol=1e-8)


def test_neighborhood_excludes_self_and_is_sorted():
    D = np.array([[0, 1, 5], [1, 0, 2], [5, 2, 0.0]])
    nb = Neighborhood.from_matrix(D)
    assert nb.order.tolist() == [[1, 2], [0, 2], [1, 0]]
    assert (np.diff(nb.distance, axis=1) >= 0).all()


def test_sbd_ignores_a_shift_that_euclidean_does_not():
    t = np.linspace(0, 1, 80)
    x = np.exp(-((t - 0.4) ** 2) / 0.003)[None]
    moved = np.exp(-((t - 0.5) ** 2) / 0.003)[None]
    assert pairwise(x, moved, "sbd")[0, 0] < 0.05
    assert pairwise(x, moved, "euclidean")[0, 0] > 1.0
    assert pairwise(x, x, "sbd")[0, 0] == pytest.approx(0.0, abs=1e-9)


def test_derivative_dtw_ignores_a_constant_offset():
    x = np.sin(np.linspace(0, 6, 60))[None]
    assert pairwise(x, x + 5.0, "ddtw")[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert pairwise(x, x + 5.0, "dtw")[0, 0] > 10

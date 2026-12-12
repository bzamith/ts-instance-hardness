import numpy as np

from tsihm.measures.temporal import MatrixProfileDiscord
from tsihm.measures.temporal.outlier.mp_discord import ab_profile, znormalized_windows


def test_discord_peak_identifies_the_series_with_a_unique_stretch():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 8 * np.pi, 100)
    X = np.sin(t) + rng.normal(0, 0.02, (20, 100))
    X[5, 40:55] += rng.normal(0, 1.5, 15)
    y = np.zeros(20, int)
    y[10:] = 1  # the second half is another class, with the same shape; it must not matter
    assert MatrixProfileDiscord(subsequence_len=12).score(X, y).argmax() == 5


def test_ab_profile_is_zero_when_the_class_contains_the_window():
    rng = np.random.default_rng(1)
    series = rng.normal(size=(1, 40))
    windows = znormalized_windows(series, 8)
    np.testing.assert_allclose(ab_profile(windows[0], windows), 0.0, atol=1e-6)

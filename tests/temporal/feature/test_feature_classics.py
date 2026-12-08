import numpy as np
import pytest

from tsihm.measures.classic import ClassicHardness
from tsihm.measures.temporal.feature.feature_classics import (
    LIKELIHOOD_SPACES,
    FeatureClassicMeasure,
    FeatureClassicsSuite,
    feature_classic_measures,
    fourier_features,
    window_features,
)


def test_fourier_magnitudes_ignore_a_circular_shift():
    x = np.random.default_rng(0).normal(size=(3, 40))
    np.testing.assert_allclose(fourier_features(x), fourier_features(np.roll(x, 7, axis=1)))


def test_window_features_summarise_consecutive_windows():
    x = np.arange(16, dtype=float)[None]
    f = window_features(x)
    assert f.shape == (1, 8)
    np.testing.assert_allclose(f[0, :4], [1.5, 5.5, 9.5, 13.5])


def test_column_names_and_counts():
    names = [m.name for m in feature_classic_measures()]
    assert len(names) == len(set(names)) == 2 * 5 + 4 * 4
    assert "CL_minirocket" in names and "F1_minirocket" not in names


@pytest.mark.parametrize("space", LIKELIHOOD_SPACES)
def test_every_code_is_bounded_and_matches_classic_on_the_same_features(space, clean):
    X, y = clean
    suite = FeatureClassicsSuite(space, random_state=0)
    for code in ("CL", "CLD"):
        score = FeatureClassicMeasure(code, suite).score(X, y)
        assert score.shape == (len(y),) and np.isfinite(score).all()
        assert score.min() >= 0 and score.max() <= 1
    features = suite.hardness(X, y).X
    expected = ClassicHardness(features, y, "euclidean", random_state=0).measure("CL")
    np.testing.assert_allclose(FeatureClassicMeasure("CL", suite).score(X, y), expected)


def test_overlap_measures_run_on_their_spaces(clean):
    X, y = clean
    for measure in feature_classic_measures():
        if measure.code.startswith("F"):
            score = measure.score(X, y)
            assert np.isfinite(score).all() and score.min() >= 0 and score.max() <= 1

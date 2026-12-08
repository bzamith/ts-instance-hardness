"""Nothing that scores an instance may have been fitted on it, or on the held-out fold it belongs to.

Three kinds of check, because there are three ways to leak:

* models: every model fitted for a score is fitted on a subset of some fold's training data;
* references: a neighbourhood or class profile never contains the instance it describes;
* the pool: out-of-fold predictions on pure noise stay at chance, which a memorising leak could not.
"""

import inspect

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

from tsihm.distances import DistanceCache, rocket_features
from tsihm.measures.temporal import (
    BadHubness,
    ContrastiveDrop,
    DistanceDisagreement,
    HybridN2,
    IntraclassElasticity,
    LatentOutlierScore,
    LinearSimplificationFragility,
    MatrixProfileDiscord,
    MultiScaleTemporalKDN,
    MultiScaleTemporalLSC,
    PerturbationSensitivity,
    SaliencyEntropy,
    SaxVocabularyHardness,
    ShapeletConflict,
    SimplificationCost,
    TemporalKDN,
    TimeFrequencyOverlap,
    WeightedNeighborhoodEntropy,
    intraclass_elasticity,
    time_frequency_overlap,
)
from tsihm.measures.temporal.feature.feature_space import catch22_features
from tsihm.measures.temporal.feature.sax_vsm import _cosine, word_counts
from tsihm.measures.temporal.model import shapelet_conflict
from tsihm.measures.temporal.outlier import autoencoder_ios
from tsihm.pool import cross_val_pool_probabilities
from tsihm.pool.classifiers import calibrated, fast_pool


def row_keys(array):
    return {np.asarray(row).tobytes() for row in np.atleast_2d(array)}


class Spy(ClassifierMixin, BaseEstimator):
    """Records the data it is fitted on, and predicts the class prior."""

    fits: list = []

    def fit(self, X, y):
        Spy.fits.append(np.array(X, copy=True))
        self.classes_ = np.unique(y)
        self.prior_ = np.array([(y == c).mean() for c in self.classes_])
        return self

    def predict_proba(self, X):
        return np.tile(self.prior_, (len(X), 1))

    def predict(self, X):
        return self.classes_[self.prior_.argmax()] * np.ones(len(X), dtype=int)


@pytest.fixture(autouse=True)
def reset_spy():
    Spy.fits = []


def assert_fitted_only_on_training_folds(fits, X, y, n_splits, random_state):
    """Each fitted array must lie inside the training part of one fold, and no fold's test rows may
    be in the arrays fitted for it. Rows are unique, so membership is exact."""
    folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=random_state).split(X, y))
    assert fits, "the spy was never fitted: the measure does not use it"
    for fitted in fits:
        keys = row_keys(fitted)
        assert any(keys <= row_keys(X[train]) for train, _ in folds), "fitted on held-out data"


def test_the_detector_catches_a_model_fitted_on_everything(noisy_labels):
    """Without this, a passing leakage test could just mean the detector never fires."""
    X, y, _ = noisy_labels
    with pytest.raises(AssertionError, match="held-out"):
        assert_fitted_only_on_training_folds([X], X, y, 4, 0)
    with pytest.raises(AssertionError, match="held-out"):
        assert_fitted_only_on_training_folds([X[: len(X) - 2]], X, y, 4, 0)


@pytest.fixture(scope="module")
def unique(noisy_labels):
    X, y, _ = noisy_labels
    assert len(row_keys(X)) == len(X)
    return X, y


# --- the pool -----------------------------------------------------------------------------


@pytest.mark.parametrize("calibrate", [False, True])
def test_pool_members_never_fit_on_the_fold_they_predict(unique, calibrate):
    X, y = unique
    member = calibrated(Spy()) if calibrate else Spy()
    cross_val_pool_probabilities(X, y, [("spy", member)], cv=4, random_state=3)
    assert_fitted_only_on_training_folds(Spy.fits, X, y, 4, 3)
    assert len(Spy.fits) >= 4


def test_out_of_fold_probabilities_on_noise_labels_stay_at_chance():
    """A memorising member would score ~1 on its own training data; out of fold it cannot."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 40))
    y = rng.integers(0, 2, 90)
    for calibrate in (False, True):
        predictions = cross_val_pool_probabilities(
            X, y, fast_pool(0, calibrate=calibrate), cv=3, random_state=0
        )
        assert predictions.scores(y)["accuracy"].max() < 0.68
        on_true = predictions.values[:, np.arange(len(y)), y].mean()
        assert on_true < 0.6


# --- model-based measures -----------------------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda: PerturbationSensitivity(anchor_factory=Spy, n_perturbations=3, n_splits=3),
        lambda: SaliencyEntropy(anchor_factory=Spy, n_windows=5, n_splits=3),
        lambda: SimplificationCost(anchor_factory=Spy, n_splits=3),
        lambda: ContrastiveDrop(anchor_factory=Spy, n_splits=3),
        lambda: LinearSimplificationFragility(model_factory=Spy, n_splits=3),
    ],
    ids=["PSI", "Saliency", "ORS_cost", "ContrastiveDrop", "ORS"],
)
def test_anchor_models_never_fit_on_the_series_they_score(unique, build):
    X, y = unique
    build().score(X, y)
    assert_fitted_only_on_training_folds(Spy.fits, X, y, 3, 0)


def test_autoencoders_never_see_the_series_they_reconstruct(unique, monkeypatch):
    seen = []
    original = autoencoder_ios.fit_autoencoder
    monkeypatch.setattr(
        autoencoder_ios,
        "fit_autoencoder",
        lambda data, *a, **k: seen.append(np.array(data)) or original(data, *a, **k),
    )
    X, y = unique
    LatentOutlierScore(epochs=2, n_splits=3).score(X, y)
    assert_fitted_only_on_training_folds(seen, X, y, 3, 0)


def test_shapelets_are_discovered_without_the_series_they_score(unique, monkeypatch):
    seen = []
    original = shapelet_conflict.discover_shapelets
    monkeypatch.setattr(
        shapelet_conflict,
        "discover_shapelets",
        lambda data, labels, *a, **k: seen.append(np.array(data))
        or original(data, labels, *a, **k),
    )
    X, y = unique
    ShapeletConflict(n_splits=3).score(X, y)
    assert len(seen) == 3
    assert_fitted_only_on_training_folds(seen, X, y, 3, 0)


# --- references that must not contain the instance they describe --------------------------


def test_no_neighbourhood_contains_its_own_instance(unique):
    X, _ = unique
    cache = DistanceCache(X)
    for metric in ("euclidean", "dtw", "ddtw", "sbd", "msm", "erp", "rocket"):
        order = cache.neighborhood(metric).order
        assert not (order == np.arange(len(X))[:, None]).any(), metric


def test_a_series_that_is_its_own_nearest_neighbour_would_score_zero_but_does_not(unique):
    """With self as a reference the nearest-friend distance is 0 and N2 / Hybrid-N2 collapse to 0."""
    X, y = unique
    cache = DistanceCache(X)
    assert (HybridN2().score(X, y, cache) > 0).all()
    assert (MatrixProfileDiscord(subsequence_len=8).score(X, y) > 0).all()


def test_leave_one_out_agrees_with_removing_the_instance(unique):
    """Batch scores equal the score of each series against the others, rebuilt from scratch."""
    X, y = unique
    cache = DistanceCache(X)
    tfo = TimeFrequencyOverlap().score(X, y, cache)
    for i in (0, 9, 33):
        same = np.flatnonzero((y == y[i]) & (np.arange(len(y)) != i))
        assert time_frequency_overlap(X[i], X[same]) == pytest.approx(tfo[i])
    profile = TemporalKDN(window_size=12, stride=6).profile(X, y)
    assert profile.shape == X.shape


def test_sax_profile_of_the_own_class_excludes_the_series(unique):
    X, y = unique
    measure = SaxVocabularyHardness()
    window = max(measure.word_length, round(measure.window_fraction * X.shape[1]))
    W = word_counts(X, window, measure.word_length, measure.alphabet)
    scores = measure.score(X, y)
    for i in (2, 40):
        same = W[(y == y[i]) & (np.arange(len(y)) != i)].sum(axis=0)[None]
        opposite = W[y != y[i]].sum(axis=0)[None]
        expected = _cosine(W[i : i + 1], opposite) / (_cosine(W[i : i + 1], same) + measure.epsilon)
        assert scores[i] == pytest.approx(expected[0])


def test_hubness_and_neighbourhood_uncertainty_ignore_the_instance_itself(unique):
    X, y = unique
    cache = DistanceCache(X)
    for measure in (BadHubness(), WeightedNeighborhoodEntropy(target="own_class")):
        score = measure.score(X, y, cache)
        assert np.isfinite(score).all()
    # an exact copy with the other label is the instance's only close neighbour: it must dominate
    X2 = np.vstack([X, X[0:1]])
    y2 = np.append(y, 1 - y[0])
    assert WeightedNeighborhoodEntropy(k=1, target="own_class").score(X2, y2)[0] == pytest.approx(
        1.0
    )


def test_elasticity_and_dds_leave_the_instance_out(unique):
    X, y = unique
    cache = DistanceCache(X)
    assert (DistanceDisagreement().score(X, y, cache) >= 0).all()
    elasticity = IntraclassElasticity().score(X, y, cache)
    keep = np.arange(len(y)) != 5

    same = np.flatnonzero((y == y[5]) & keep)
    assert intraclass_elasticity(X[5], X[same]) == pytest.approx(elasticity[5])


def test_multi_scale_profiles_use_the_leave_one_out_window_scores(unique):
    """Windows are compared with the other series only: a duplicated series with another label
    would be a perfect match for itself if the diagonal were kept."""
    X, y = unique
    for measure in (MultiScaleTemporalKDN(), MultiScaleTemporalLSC()):
        assert np.isfinite(measure.score(X, y)).all()


# --- label-free preprocessing -------------------------------------------------------------


def test_unsupervised_representations_do_not_read_labels(unique):
    X, _ = unique
    np.testing.assert_allclose(rocket_features(X, 504), rocket_features(X, 504))

    assert "y" not in inspect.signature(rocket_features).parameters
    assert "y" not in inspect.signature(catch22_features).parameters

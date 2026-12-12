import numpy as np
import pytest

from tsihm.pool import (
    OutOfFoldProbabilities,
    cross_val_pool_probabilities,
    default_pool,
    pool_signature,
)
from tsihm.pool.classifiers import fast_pool


def test_out_of_fold_probabilities_are_distributions(predictions, noisy_labels):
    _, y, _ = noisy_labels
    assert predictions.values.shape == (3, len(y), 2)
    np.testing.assert_allclose(predictions.values.sum(axis=2), 1.0, atol=1e-6)
    scores = predictions.scores(y)
    assert list(scores.columns) == [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "log_loss",
        "brier",
        "ece",
    ]
    assert ((scores.iloc[:, 1:] >= 0) & (scores.iloc[:, 1:] <= 1)).all().all()


def test_pool_rejects_classes_smaller_than_the_fold_count(clean):
    X, y = clean
    y = y.copy()
    y[:2] = 2
    with pytest.raises(ValueError, match="smallest class"):
        cross_val_pool_probabilities(X, y, fast_pool(0), cv=5)


def test_macro_scores_expose_a_member_that_ignores_the_minority_class():
    y = np.array([0] * 9 + [1])
    always_majority = np.tile([1.0, 0.0], (10, 1))[None]
    scores = OutOfFoldProbabilities(always_majority, ["m"], np.array([0, 1]), 5).scores(y)
    assert scores.loc[0, "accuracy"] == 0.9
    assert scores.loc[0, "recall"] == 0.5
    assert scores.loc[0, "f1"] < 0.5


def test_every_member_of_the_pool_gives_graded_probabilities(predictions):
    """A one-hot member would turn the `probability` reference into the `error` reference."""
    for name, member in zip(predictions.model_names, predictions.values, strict=True):
        assert len(np.unique(member.round(6))) > 2, name


def test_default_pool_members_expose_real_probabilities():
    for name, estimator in default_pool(0):
        assert hasattr(estimator.estimator, "predict_proba"), name


def test_pool_signature_changes_with_the_pool_and_the_fold_count():
    pool = fast_pool(0)
    assert pool_signature(pool) == pool_signature(fast_pool(0))
    assert pool_signature(pool) != pool_signature(fast_pool(1))
    assert pool_signature(pool) != pool_signature(pool[:2])
    assert pool_signature(pool, cv=5) != pool_signature(pool, cv=3)


def test_stored_probabilities_load_back_as_they_were_saved(tmp_path, predictions):
    path = tmp_path / "oof.npz"
    np.savez(
        path,
        values=predictions.values,
        model_names=np.array(predictions.model_names),
        classes=predictions.classes,
        n_folds=predictions.n_folds,
    )
    loaded = OutOfFoldProbabilities.load(path)
    np.testing.assert_array_equal(loaded.values, predictions.values)
    assert loaded.model_names == predictions.model_names and loaded.n_folds == predictions.n_folds

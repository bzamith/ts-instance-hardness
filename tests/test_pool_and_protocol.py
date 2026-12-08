import numpy as np
import pandas as pd
import pytest

from tsihm import experiment
from tsihm.data import TimeSeriesDataset
from tsihm.evaluation import (
    CorrelationStudy,
    friedman_nemenyi,
    holm_adjust,
    paired_comparison,
    rank_biserial,
    spearman_against_reference,
)
from tsihm.experiment import _pool_predictions, _stored_members
from tsihm.measures import HardnessEvaluator, default_measures
from tsihm.measures.base import BaseTSMeasure
from tsihm.measures.temporal import DistanceDisagreement
from tsihm.pool import (
    OutOfFoldProbabilities,
    cross_val_pool_probabilities,
    default_pool,
    pool_signature,
)
from tsihm.pool.classifiers import fast_pool
from tsihm.reference import reference_hardness


@pytest.fixture(scope="module")
def predictions(noisy_labels):
    X, y, _ = noisy_labels
    return cross_val_pool_probabilities(X, y, fast_pool(0), cv=3, random_state=0)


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


def test_references_flag_the_flipped_labels(predictions, noisy_labels):
    _, y, flipped = noisy_labels
    for reference in reference_hardness(y, predictions).values():
        assert ((reference >= 0) & (reference <= 1)).all()
        assert reference[flipped].mean() > np.delete(reference, flipped).mean()


def test_reference_matches_the_definition(predictions, noisy_labels):
    _, y, _ = noisy_labels
    expected = 1 - predictions.values[:, np.arange(len(y)), y].mean(axis=0)
    np.testing.assert_allclose(reference_hardness(y, predictions)["probability"], expected)


def test_full_pipeline_recovers_the_reference_ranking(noisy_labels, predictions):
    X, y, _ = noisy_labels
    evaluator = HardnessEvaluator(default_measures(0))
    measures = evaluator.compute(X, y)
    assert measures.shape == (len(y), len(default_measures(0)))
    assert set(evaluator.timings) == set(measures.columns)
    rho = spearman_against_reference(measures, reference_hardness(y, predictions)["probability"])
    assert rho["kDN_dtw"] > 0.3 and rho["TKDN"] > 0.3


def test_evaluator_rejects_duplicate_names():
    with pytest.raises(ValueError, match="unique"):
        HardnessEvaluator([DistanceDisagreement(), DistanceDisagreement()])


def test_evaluator_can_degrade_a_failing_measure_to_nan(clean):
    class Broken(BaseTSMeasure):
        name, axis = "broken", "raw"

        def score(self, X, y, cache=None):
            raise RuntimeError("boom")

    X, y = clean
    with pytest.raises(Exception, match="boom"):
        HardnessEvaluator([Broken()]).compute(X, y)
    assert HardnessEvaluator([Broken()], on_error="nan").compute(X, y)["broken"].isna().all()


def test_spearman_marks_constant_measures_as_nan():
    frame = pd.DataFrame({"flat": np.ones(10), "rising": np.arange(10.0)})
    rho = spearman_against_reference(frame, np.arange(10.0))
    assert np.isnan(rho["flat"]) and rho["rising"] == pytest.approx(1.0)


def test_holm_is_monotone_and_bounded():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])


def test_rank_biserial_extremes():
    assert rank_biserial([1, 2, 3]) == 1.0
    assert rank_biserial([-1, -2]) == -1.0
    assert rank_biserial([0, 0]) == 0.0


def test_friedman_ranks_the_consistently_best_method_first():
    rng = np.random.default_rng(0)
    base = rng.uniform(size=(12, 1))
    table = pd.DataFrame({"a": base[:, 0], "b": base[:, 0] + 0.3, "c": base[:, 0] + 0.6})
    result = friedman_nemenyi(table)
    assert list(result.average_ranks.index) == ["a", "b", "c"] and result.significant


def test_study_summary_and_ranks():
    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        {
            "good": rng.uniform(0.6, 0.9, 10),
            "mid": rng.uniform(0.2, 0.5, 10),
            "bad": rng.uniform(-0.2, 0.1, 10),
        }
    )
    study = CorrelationStudy(table)
    assert study.summary().index[0] == "good"
    assert study.ranks().average_ranks.index[0] == "good"
    comparison = paired_comparison(table, ["mid", "bad"], baseline="good")
    assert (comparison["mean_diff"] < 0).all() and (comparison["p_holm"] >= comparison["p"]).all()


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


def test_default_pool_has_one_member_per_family_of_the_taxonomy():
    assert [name for name, _ in default_pool(0)] == [
        "knn_dtw", "rocket", "tsf", "catch22", "rdst", "boss", "fcn", "hc2",
    ]  # fmt: skip


def test_pool_signature_changes_with_the_pool_and_the_fold_count():
    pool = fast_pool(0)
    assert pool_signature(pool) == pool_signature(fast_pool(0))
    assert pool_signature(pool) != pool_signature(fast_pool(1))
    assert pool_signature(pool) != pool_signature(pool[:2])
    assert pool_signature(pool, cv=5) != pool_signature(pool, cv=3)


@pytest.fixture
def toy(noisy_labels):
    X, y, _ = noisy_labels
    return TimeSeriesDataset("toy", X, y, np.array([0, 1]))


def count_members_run(monkeypatch):
    run = []
    original = experiment.cross_val_pool_probabilities

    def spy(X, y, pool, *args, **kwargs):
        run.extend(name for name, _ in pool)
        return original(X, y, pool, *args, **kwargs)

    monkeypatch.setattr(experiment, "cross_val_pool_probabilities", spy)
    return run


def test_a_member_added_to_the_pool_is_the_only_one_run(tmp_path, toy, monkeypatch):
    path = tmp_path / "oof.npz"
    pool = fast_pool(0)
    first = _pool_predictions(toy, 0, path, pool[:2])
    run = count_members_run(monkeypatch)
    again = _pool_predictions(toy, 0, path, pool)
    assert run == [pool[2][0]]
    np.testing.assert_array_equal(again.values[:2], first.values)
    assert again.model_names == [name for name, _ in pool]


def test_a_member_whose_settings_changed_is_rerun(tmp_path, toy, monkeypatch):
    path = tmp_path / "oof.npz"
    _pool_predictions(toy, 0, path, fast_pool(0))
    run = count_members_run(monkeypatch)
    _pool_predictions(toy, 0, path, fast_pool(0)[:2] + fast_pool(1)[2:])
    assert run == ["catch22"]


def test_new_members_use_the_folds_of_the_stored_ones(tmp_path, toy):
    path = tmp_path / "oof.npz"
    pool = fast_pool(0)
    _pool_predictions(toy, 0, path, pool[:1])
    both = _pool_predictions(toy, 0, path, pool[:2])
    together = cross_val_pool_probabilities(toy.X, toy.y, pool[:2], random_state=0)
    np.testing.assert_allclose(both.values, together.values)


def test_a_file_signed_for_the_whole_pool_is_read_when_it_is_a_prefix(tmp_path, toy):
    pool = fast_pool(0)
    stored = cross_val_pool_probabilities(toy.X, toy.y, pool[:2], random_state=0)
    path = tmp_path / "old.npz"
    np.savez(
        path,
        values=stored.values,
        model_names=np.array(stored.model_names),
        classes=stored.classes,
        n_folds=stored.n_folds,
        signature=pool_signature(pool[:2]),
    )
    reused = _stored_members(path, pool)
    assert set(reused) == {"knn_dtw", "rocket"}
    assert all(np.isnan(seconds) for _, seconds in reused.values())
    assert _stored_members(path, pool[1:]) == {}
    assert _stored_members(tmp_path / "missing.npz", pool) == {}

import numpy as np
import pytest

from study import experiment
from study.experiment import _pool_predictions, _stored_members
from tsihm.data import TimeSeriesDataset
from tsihm.pool import cross_val_pool_probabilities, pool_signature
from tsihm.pool.classifiers import fast_pool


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

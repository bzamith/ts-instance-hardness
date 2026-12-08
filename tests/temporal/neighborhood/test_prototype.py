import numpy as np

from helpers import flipped_vs_rest
from test_leakage import assert_fitted_only_on_training_folds
from tsihm.distances import DistanceCache
from tsihm.measures.temporal import PrototypeMargin
from tsihm.measures.temporal.neighborhood import prototype
from tsihm.measures.temporal.neighborhood.prototype import medoid_margin


def brute_force_medoid_margin(D, y):
    classes = np.unique(y)

    def medoid(members):
        sub = D[np.ix_(members, members)]
        return members[sub.sum(axis=1).argmin()]

    full = {c: medoid(np.flatnonzero(y == c)) for c in classes}
    out = np.zeros(len(y))
    for i in range(len(y)):
        rest = np.flatnonzero((y == y[i]) & (np.arange(len(y)) != i))
        own = D[i, medoid(rest)]
        other = min(D[i, full[c]] for c in classes if c != y[i])
        out[i] = own / (own + other)
    return out


def test_leave_one_out_medoid_matches_removing_the_instance(clean):
    X, y = clean
    D = DistanceCache(X).matrix("dtw")
    np.testing.assert_allclose(medoid_margin(D, y), brute_force_medoid_margin(D, y))


def test_a_class_of_one_has_a_neutral_margin():
    D = np.array([[0, 1, 2.0], [1, 0, 3], [2, 3, 0]])
    assert medoid_margin(D, np.array([0, 0, 1]))[2] == 0.5


def test_dba_prototypes_are_built_without_the_series_they_score(noisy_labels, monkeypatch):
    seen = []
    original = prototype.elastic_barycenter_average
    monkeypatch.setattr(
        prototype,
        "elastic_barycenter_average",
        lambda data, *a, **k: seen.append(np.array(data)[:, 0, :]) or original(data, *a, **k),
    )
    X, y, _ = noisy_labels
    scores = PrototypeMargin("dba", n_splits=3).score(X, y)
    assert len(seen) == 3 * 2
    assert_fitted_only_on_training_folds(seen, X, y, 3, 0)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_prototype_margins_flag_flipped_labels(noisy_labels):
    X, y, flipped = noisy_labels
    for measure in (PrototypeMargin("medoid"), PrototypeMargin("dba", n_splits=3)):
        hard, easy = flipped_vs_rest(measure.score(X, y), y, flipped)
        assert hard > easy, measure.name

import numpy as np
import pytest

from tsihm.distances import DistanceCache
from tsihm.measures.classic import (
    CLASSIC_MEASURES,
    ClassicHardness,
    classic_measures,
)
from tsihm.measures.classic.suite import ClassicSuite


def test_kdn_matches_brute_force(clean):
    X, y = clean
    D = DistanceCache(X).matrix("euclidean")
    expected = []
    for i in range(len(y)):
        order = [j for j in np.argsort(D[i]) if j != i][:5]
        expected.append(np.mean(y[order] != y[i]))
    result = ClassicHardness(X, y, distance="euclidean").measure("kDN")
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("distance", ["euclidean", "dtw"])
def test_all_measures_are_bounded_and_finite(noisy_labels, distance):
    X, y, _ = noisy_labels
    table = ClassicHardness(X, y, distance=distance, random_state=0).compute()
    assert list(table.columns) == list(CLASSIC_MEASURES)
    assert np.isfinite(table.to_numpy()).all()
    assert table.to_numpy().min() >= -1e-9 and table.to_numpy().max() <= 1 + 1e-9


@pytest.mark.parametrize("measure", ["kDN", "N1", "N2", "LSC", "Harmfulness", "DCP", "CLD"])
def test_mislabelled_instances_are_harder(noisy_labels, measure):
    X, y, flipped = noisy_labels
    score = ClassicHardness(X, y, distance="euclidean", random_state=0).measure(measure)
    rest = np.setdiff1d(np.arange(len(y)), flipped)
    assert score[flipped].mean() >= score[rest].mean()


def test_duplicated_series_do_not_break_mst():
    X = np.tile(np.arange(10.0), (6, 1))
    y = np.array([0, 0, 0, 1, 1, 1])
    assert np.isfinite(ClassicHardness(X, y, distance="euclidean").measure("N1")).all()


def test_unknown_measure_is_rejected(clean):
    X, y = clean
    with pytest.raises(KeyError):
        ClassicHardness(X, y).measure("nope")


def test_neighbourhood_measures_run_with_both_distances():
    names = [m.name for m in classic_measures(("euclidean", "dtw"))]
    assert {"kDN_euclidean", "kDN_dtw", "N2_euclidean", "N2_dtw"} <= set(names)
    assert names.count("DS") == 1 and "DS_dtw" not in names
    assert len(names) == len(set(names))


def test_asking_for_no_measures_gives_none_not_all():
    assert ClassicSuite().measures([]) == []
    names = [m.name for m in classic_measures(("dtw",), names=("kDN", "N2"))]
    assert names == ["kDN_dtw", "N2_dtw"]

import numpy as np
import pytest

from study import experiment
from tsihm.measures.base import BaseTSMeasure
from tsihm.measures.classic import classic_measures
from tsihm.measures.pipeline import default_measures
from tsihm.measures.temporal import (
    MultiScaleTemporalKDN,
    MultiScaleTemporalLSC,
    ShapeletConflict,
    TemporalKDN,
)
from tsihm.measures.temporal.feature.feature_classics import (
    FeatureClassicMeasure,
    FeatureClassicsSuite,
)


class Counting(BaseTSMeasure):
    """Records how often it is computed; ``seed`` makes it depend on the seed."""

    axis = "raw"
    computed: list[str] = []

    def __init__(self, name, seed=None):
        self.name, self.random_state = name, seed

    def score(self, X, y, cache=None):
        Counting.computed.append(self.name)
        return np.arange(len(y), dtype=float) + (self.random_state or 0)


def test_which_measures_depend_on_the_seed():
    by_name = {m.name: m for m in default_measures(0)}
    for name in ("kDN_dtw", "LSC_euclidean", "CL", "F2", "TKDN", "mTLSC", "CL_catch22"):
        assert not by_name[name].seed_dependent, name
    for name in ("DS", "TD_P", "SMC", "CL_interval", "CL_minirocket"):
        assert by_name[name].seed_dependent, name
    assert not TemporalKDN().seed_dependent and ShapeletConflict(random_state=0).seed_dependent
    assert not FeatureClassicMeasure("F1", FeatureClassicsSuite("window")).seed_dependent
    assert all(m.seed_dependent for m in classic_measures(names=("DS", "DCP", "TD_P", "TD_U")))


@pytest.fixture
def counting(monkeypatch):
    Counting.computed = []
    monkeypatch.setattr(
        experiment,
        "default_measures",
        lambda seed: [Counting("fixed"), Counting("random", seed=seed)],
    )
    return Counting


def test_a_seed_independent_measure_is_computed_once_for_all_seeds(tmp_path, toy, counting):
    experiment.run_dataset(toy, 0, tmp_path, fast=True, share_across_seeds=True)
    experiment.run_dataset(toy, 13, tmp_path, fast=True, share_across_seeds=True)
    assert counting.computed == ["fixed", "random", "random"]
    other = (tmp_path / "seed=13" / "toy" / "measures.csv").read_text()
    assert other.splitlines()[0] == "fixed,random"


def test_without_sharing_every_seed_computes_everything(tmp_path, toy, counting):
    """Synthetic conditions are different data for every seed, so they must not borrow."""
    experiment.run_dataset(toy, 0, tmp_path, fast=True)
    experiment.run_dataset(toy, 13, tmp_path, fast=True)
    assert counting.computed == ["fixed", "random", "fixed", "random"]


def test_a_lent_measure_of_an_older_version_is_recomputed(tmp_path, toy, counting):
    experiment.run_dataset(toy, 0, tmp_path, fast=True, share_across_seeds=True)
    Counting.version = 2
    try:
        experiment.run_dataset(toy, 13, tmp_path, fast=True, share_across_seeds=True)
    finally:
        del Counting.version
    assert counting.computed == ["fixed", "random", "fixed", "random"]


def test_dtw_inside_the_windows_is_the_measure_already_in_the_pipeline(noisy_labels):
    X, y, _ = noisy_labels
    for measure in (MultiScaleTemporalKDN, MultiScaleTemporalLSC):
        np.testing.assert_allclose(measure(distance="dtw").score(X, y), measure().score(X, y))


def test_window_variants_are_named_by_their_distance_and_differ_from_dtw(noisy_labels):
    X, y, _ = noisy_labels
    names = {m.name for m in default_measures(0)}
    assert {"mTN2", "mTLSC_msm", "mTKDN_ddtw", "mTN2_sbd"} <= names
    assert len(names) == len(default_measures(0))
    reference = MultiScaleTemporalLSC().score(X, y)
    assert not np.allclose(MultiScaleTemporalLSC(distance="sbd").score(X, y), reference)


def test_every_distance_measure_runs_under_each_distance_and_erp_and_rocket_are_left_out():
    names = {m.name for m in default_measures(0)}
    for stem in ("kDN", "TKDN", "IH_hub", "wDNE", "wDNE_own", "Diffusion", "Proto_medoid", "mTKDN"):
        for distance in ("euclidean", "msm", "sbd", "ddtw"):
            assert (f"{stem}_{distance}" if stem != "kDN" else f"kDN_{distance}") in names
    assert not [n for n in names if "erp" in n or "ROCKET" in n or n == "Hybrid_N2"]

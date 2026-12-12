from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from study import experiment
from study.validation import (
    BASE_SETTING,
    FACTOR_LEVELS,
    detection_auc,
    factor_study,
    factor_table,
    local_conflict_detection,
    localisation_grid,
    localisation_scores,
    make_controlled_tsc,
    make_local_conflict,
    synthetic_settings,
    trends,
)
from study.validation.localisation import tkdn_profile
from tsihm.distances import DistanceCache
from tsihm.measures.classic import classic_measures
from tsihm.measures.temporal import TemporalKDN

# --- generators ---------------------------------------------------------------------------


def test_controlled_data_are_reproducible_znormalised_and_balanced():
    X, y, mask = make_controlled_tsc(BASE_SETTING, seed=3)
    X2, y2, _ = make_controlled_tsc(BASE_SETTING, seed=3)
    np.testing.assert_array_equal(X, X2)
    assert X.shape == (BASE_SETTING.n_per_class * 2, BASE_SETTING.length)
    np.testing.assert_allclose(X.mean(axis=1), 0, atol=1e-9)
    np.testing.assert_allclose(X.std(axis=1), 1, atol=1e-9)
    assert np.bincount(y).tolist() == [BASE_SETTING.n_per_class] * 2
    assert mask.sum() == round(0.65 * 100) - round(0.35 * 100)


def class_gap(setting):
    """Distance between the class means, over the within-class spread, inside the window."""
    X, y, mask = make_controlled_tsc(setting, seed=0)
    inside = X[:, mask]
    gap = np.linalg.norm(inside[y == 0].mean(axis=0) - inside[y == 1].mean(axis=0))
    return gap / inside.std()


def test_overlap_removes_the_class_signal():
    separated = class_gap(replace(BASE_SETTING, overlap=0.0, noise=0.3))
    identical = class_gap(replace(BASE_SETTING, overlap=1.0, noise=0.3))
    assert separated > 3 * identical


def test_noise_warping_and_shift_change_the_series_but_not_the_labels():
    X0, y0, _ = make_controlled_tsc(BASE_SETTING, 0)
    for change in ({"noise": 1.5}, {"warping": 0.1}, {"phase_shift": 0.2}):
        X1, y1, _ = make_controlled_tsc(replace(BASE_SETTING, **change), 0)
        np.testing.assert_array_equal(y0, y1)
        assert not np.allclose(X0, X1)


def test_the_grid_has_the_base_once_and_one_setting_per_other_level():
    settings = synthetic_settings()
    names = [s.name for s in settings]
    assert names[0] == "base" and len(names) == len(set(names))
    expected = 1 + sum(len(levels) - 1 for levels in FACTOR_LEVELS.values())
    assert len(settings) == expected
    for factor, levels in FACTOR_LEVELS.items():
        assert getattr(BASE_SETTING, factor) in levels  # so that "base" is one of its levels


def test_conflict_is_planted_only_on_hybrids_in_the_second_region():
    data = make_local_conflict(conflict_width=0.2, hybrid_fraction=0.3, seed=1)
    assert data.hybrid.any() and not data.hybrid.all()
    assert not data.conflict[~data.hybrid].any()
    columns = np.flatnonzero(data.conflict[data.hybrid][0])
    assert (data.conflict[data.hybrid] == data.conflict[data.hybrid][0]).all()
    assert columns.min() >= round(0.6 * data.X.shape[1]) and np.ptp(columns) + 1 == len(columns)


def test_conflict_width_is_validated():
    with pytest.raises(ValueError):
        make_local_conflict(conflict_width=0.6)


# --- localisation -------------------------------------------------------------------------


def test_detection_auc_known_values():
    assert detection_auc(np.array([3.0, 2.0, 1.0, 0.0]), np.array([1, 1, 0, 0])) == 1.0
    assert detection_auc(np.array([0.0, 1.0, 2.0, 3.0]), np.array([1, 1, 0, 0])) == 0.0
    assert detection_auc(np.ones(4), np.array([1, 0, 1, 0])) == 0.5
    assert np.isnan(detection_auc(np.ones(3), np.ones(3, bool)))


def test_a_constant_profile_has_no_localisation():
    conflict = np.zeros((3, 20), bool)
    conflict[:, 5:10] = True
    result = localisation_scores(np.ones((3, 20)), conflict)
    assert result["auc"] == 0.5 and result["contrast"] == 0.0


def test_a_perfect_profile_is_perfectly_localised():
    conflict = np.zeros((3, 20), bool)
    conflict[:, 5:10] = True
    result = localisation_scores(conflict.astype(float), conflict)
    assert result == {"auc": 1.0, "hit_rate": 1.0, "contrast": 1.0}


def test_rows_without_conflict_are_ignored():
    conflict = np.zeros((2, 10), bool)
    conflict[0, 2:5] = True
    profile = np.vstack([conflict[0].astype(float), np.random.default_rng(0).random(10)])
    assert localisation_scores(profile, conflict)["auc"] == 1.0


def test_tkdn_profile_localises_the_planted_conflict():
    data = make_local_conflict(conflict_width=0.2, seed=0)
    window = round(0.2 * data.X.shape[1])
    result = localisation_scores(tkdn_profile(window)(data.X, data.y), data.conflict)
    assert result["auc"] > 0.8 and result["hit_rate"] > 0.6 and result["contrast"] > 0


def test_the_whole_series_kdn_cannot_localise(clean):
    """Spread over time, a single score per series is constant, so it cannot point anywhere."""
    data = make_local_conflict(conflict_width=0.2, seed=0)

    score = classic_measures(("dtw",), names=("kDN",))[0].score(
        data.X, data.y, DistanceCache(data.X)
    )
    constant_in_time = np.tile(score[:, None], (1, data.X.shape[1]))
    assert localisation_scores(constant_in_time, data.conflict)["auc"] == 0.5


def test_localisation_grid_shape_and_columns():
    grid = localisation_grid(
        conflict_widths=(0.1, 0.2), window_fractions=(0.1, 0.2), n_per_class=20
    )
    assert set(grid["profile"]) == {"TKDN", "TLSC"}
    assert len(grid) == 2 * 2 * 2
    assert {"auc", "hit_rate", "contrast"} <= set(grid.columns)
    assert grid["auc"].between(0, 1).all()


def test_conflict_detection_table_has_a_row_per_measure():
    table = local_conflict_detection([TemporalKDN()], conflict_widths=(0.1, 0.2), n_per_class=20)
    assert table.index.tolist() == ["TKDN"] and list(table.columns) == [0.1, 0.2]
    assert table.to_numpy().min() >= 0


# --- factor study -------------------------------------------------------------------------


def tiny(setting):
    return replace(setting, n_per_class=25, length=60)


def test_factor_study_runs_the_real_protocol_on_each_condition_and_reuses_the_artifacts(
    tmp_path, monkeypatch
):
    calls = []

    def panel(seed):
        class Counting(type(classic_measures(("dtw",), names=("kDN",))[0])):
            def score(self, X, y, cache=None):
                calls.append(1)
                return super().score(X, y, cache)

        return [Counting("kDN", classic_measures(("dtw",), names=("kDN",))[0].suite)]

    monkeypatch.setattr(experiment, "default_measures", panel)
    settings = [tiny(BASE_SETTING), tiny(replace(BASE_SETTING, name="noise=1.5", noise=1.5))]
    results = factor_study(tmp_path, settings, seeds=(0,), fast=True)

    assert set(results["condition"]) == {"base", "noise=1.5"}
    assert set(results["reference"]) == {"probability", "error"}
    assert set(results["measure"]) == {"kDN_dtw"}
    assert len(results) == 2 * 2
    assert results["rho"].between(-1, 1).all()
    for condition in ("base", "noise=1.5"):  # the artifacts of a real dataset, per condition
        folder = tmp_path / "seed=0" / condition
        assert {"oof_probabilities.npz", "references.csv", "measures.csv", "pool_scores.csv"} <= {
            f.name for f in folder.iterdir()
        }
    assert len(calls) == 2

    factor_study(tmp_path, settings, seeds=(0,), fast=True)
    assert len(calls) == 2  # read back, not recomputed


def test_the_data_follow_the_seed():
    a, _, _ = make_controlled_tsc(tiny(BASE_SETTING), seed=0)
    b, _, _ = make_controlled_tsc(tiny(BASE_SETTING), seed=1)
    assert not np.allclose(a, b)


def test_trends_orders_the_levels_and_signs_the_trend():
    levels = FACTOR_LEVELS["noise"]
    rows = []
    for level in levels:
        name = "base" if level == BASE_SETTING.noise else f"noise={level}"
        rows.append(
            {
                "condition": name,
                "seed": 0,
                "reference": "probability",
                "measure": "falling",
                "rho": 1 - level,
            }
        )
        rows.append(
            {
                "condition": name,
                "seed": 0,
                "reference": "probability",
                "measure": "rising",
                "rho": level,
            }
        )
    for factor, other in FACTOR_LEVELS.items():
        if factor == "noise":
            continue
        for level in other:
            name = "base" if level == getattr(BASE_SETTING, factor) else f"{factor}={level}"
            for measure in ("falling", "rising"):
                rows.append(
                    {
                        "condition": name,
                        "seed": 0,
                        "reference": "probability",
                        "measure": measure,
                        "rho": 0.5,
                    }
                )
    table = trends(pd.DataFrame(rows))
    noise = table[table["factor"] == "noise"].set_index("measure")
    assert noise.loc["falling", "trend"] == pytest.approx(-1.0)
    assert noise.loc["rising", "trend"] == pytest.approx(1.0)


def test_a_factor_table_has_only_its_own_levels_in_order():
    rows = []
    for factor, levels in FACTOR_LEVELS.items():
        for level in levels:
            name = "base" if level == getattr(BASE_SETTING, factor) else f"{factor}={level}"
            rows.append(
                {
                    "condition": name,
                    "seed": 0,
                    "reference": "probability",
                    "measure": "m",
                    "rho": 0.5,
                }
            )
    table = trends(pd.DataFrame(rows))
    block = factor_table(table, "n_classes")
    assert list(block.columns) == ["trend", "2", "3", "5", "8"]
    assert not block.drop(columns="trend").isna().any().any()
    assert list(factor_table(table, "noise").columns) == [
        "trend",
        "0.1",
        "0.3",
        "0.5",
        "1.0",
        "1.5",
    ]


def test_a_constant_measure_counts_as_zero_and_one_constant_everywhere_is_dropped():
    rows = [
        {"condition": c, "seed": 0, "reference": "probability", "measure": m, "rho": rho}
        for c, level in (("base", 2), ("n_classes=3", 3), ("n_classes=5", 5))
        for m, rho in (("tree", np.nan if level == 2 else 0.4), ("balance", np.nan), ("knn", 0.5))
    ]
    table = trends(pd.DataFrame(rows))
    block = factor_table(table, "n_classes")
    assert "balance" not in block.index
    assert block.loc["tree", "2"] == 0.0 and block.loc["tree", "3"] == 0.4
    assert not np.isnan(block.loc["tree", "trend"])

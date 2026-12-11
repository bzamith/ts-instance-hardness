import numpy as np
import pandas as pd
import pytest

from tsihm.analysis.ablation.components import VARIANTS, component_rho, summarise, variant_scores
from tsihm.measures.temporal import MultiScaleTemporalLSC


def test_the_full_variant_is_the_measure_itself(noisy_labels):
    X, y, _ = noisy_labels
    scores = variant_scores(X, y)
    assert list(scores.columns) == list(VARIANTS)
    np.testing.assert_allclose(scores["full"], MultiScaleTemporalLSC().score(X, y))
    np.testing.assert_allclose(
        scores["N2 instead of LSC"], MultiScaleTemporalLSC(local_measure="n2").score(X, y)
    )


def test_peak_and_mean_variants_bracket_the_blend(noisy_labels):
    X, y, _ = noisy_labels
    scores = variant_scores(X, y)
    middle = (scores["peak only (alpha 1)"] + scores["mean only (alpha 0)"]) / 2
    np.testing.assert_allclose(scores["full"], middle)
    assert (scores["peak only (alpha 1)"] >= scores["mean only (alpha 0)"] - 1e-12).all()


def test_scores_are_stored_and_correlated_with_every_seed(tmp_path, noisy_labels):
    X, y, _ = noisy_labels
    rng = np.random.default_rng(0)
    for seed in (0, 1):
        folder = tmp_path / f"seed={seed}" / "toy"
        folder.mkdir(parents=True)
        pd.DataFrame(
            {"probability": rng.uniform(size=len(y)), "error": rng.uniform(size=len(y))}
        ).to_csv(folder / "references.csv", index=False)
    calls = []

    def load(name):
        calls.append(name)
        return X, y

    tables = component_rho(tmp_path, ["toy"], (0, 1), load)
    component_rho(tmp_path, ["toy"], (0, 1), load)
    assert calls == ["toy"]
    assert tables["probability"].shape == (1, len(VARIANTS))
    assert (tmp_path / "ablation_components" / "toy.csv").exists()


def test_summary_compares_every_variant_with_the_full_measure():
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.uniform(0.2, 0.8, (8, len(VARIANTS))), columns=list(VARIANTS))
    summary = summarise(table)
    assert np.isnan(summary.loc["full", "mean_diff"])
    assert summary.loc["scale 0.05", "mean_diff"] == pytest.approx(
        (table["scale 0.05"] - table["full"]).mean()
    )

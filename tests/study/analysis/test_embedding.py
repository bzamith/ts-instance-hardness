import numpy as np
import pandas as pd

from study.analysis.embedding import cross_validated_auc, embed, hard_labels, ranks_against


def test_hard_labels_are_the_top_quartile_and_none_when_a_side_is_too_small():
    assert hard_labels(np.arange(100.0)).sum() == 25
    assert hard_labels(np.r_[np.ones(3), np.zeros(97)]) is None
    coarse = np.r_[np.zeros(80), np.ones(20)]
    assert hard_labels(coarse).sum() == 20


def test_the_projection_separates_hard_series_when_a_measure_tracks_hardness():
    rng = np.random.default_rng(0)
    hardness = rng.uniform(size=200)
    measures = pd.DataFrame(
        {
            "good": hardness + rng.normal(0, 0.1, 200),
            "noise_a": rng.normal(size=200),
            "noise_b": rng.normal(size=200),
        }
    )
    coordinates, auc = embed(measures, hardness)
    assert list(coordinates.columns) == ["pca_1", "pca_2", "pls_1", "pls_2"]
    assert auc["auc_pls"] > 0.85 and auc["auc_all"] > 0.85
    assert auc["auc_best_single"] >= auc["auc_pls"] - 0.05


def test_pls_axes_are_fitted_inside_the_folds_so_noise_scores_at_chance():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(120, 40))
    reference = rng.uniform(size=120)
    hard = reference >= np.quantile(reference, 0.75)
    assert abs(cross_validated_auc(features, hard, reference, projection="pls") - 0.5) < 0.15


def test_a_held_out_series_is_ranked_against_the_training_ones():
    train = np.array([[1.0], [2.0], [3.0], [4.0]])
    ranks = ranks_against(train, np.array([[0.0], [2.5], [2.0], [9.0]]))[:, 0]
    assert list(ranks) == [0.0, 0.5, 0.375, 1.0]

import numpy as np

from tsihm.measures.temporal import (
    MatrixProfileOutlier,
    matrix_profile_outlier_factor,
)


def test_matrix_profile_lof_flags_a_series_with_a_discord():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 8 * np.pi, 120)
    normal = np.sin(t) + rng.normal(0, 0.02, (25, 120))
    odd = np.sin(t) + rng.normal(0, 0.02, 120)
    odd[50:62] += rng.normal(0, 1.5, 12)
    assert matrix_profile_outlier_factor(odd, normal, 12) > matrix_profile_outlier_factor(
        normal[0] * 1.0, normal[1:], 12
    )


def test_matrix_profile_batch_scores_the_odd_series_highest():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 8 * np.pi, 120)
    X = np.sin(t) + rng.normal(0, 0.02, (25, 120))
    X[7, 50:62] += rng.normal(0, 1.5, 12)
    score = MatrixProfileOutlier(subsequence_len=12).score(X, np.zeros(25, int))
    assert score.argmax() == 7

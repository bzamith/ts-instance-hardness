from study.analysis.in_sample import is_in_sample, without_in_sample


def test_trees_likelihoods_and_overlap_are_in_sample_with_their_temporal_variants():
    for name in ("DS", "TD_U", "CL", "CLD", "F3", "DS_shapelet", "CLD_catch22", "F1_fourier"):
        assert is_in_sample(name)


def test_leave_one_out_and_cross_fitted_measures_are_kept():
    names = ["kDN_dtw", "CB", "MV", "ORS", "mTKDN", "RidgeLOO", "DDS", "CLUSTER", "F"]
    assert without_in_sample(names) == names

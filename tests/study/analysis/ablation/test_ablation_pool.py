import numpy as np
import pandas as pd

from study.analysis.ablation.pool import ablation_rho, ablations, condensed, restricted, summarise
from tsihm.pool import OutOfFoldProbabilities


def predictions(rng, names=("a", "b", "c"), n=40):
    raw = rng.dirichlet([1, 1], size=(len(names), n))
    return OutOfFoldProbabilities(raw, list(names), np.array([0, 1]), 5)


def test_there_is_one_ablation_per_member_and_per_pair():
    found = ablations(["a", "b", "c", "d"])
    assert len(found) == 1 + 4 + 6
    assert found["full"] == () and found["-a"] == ("a",) and found["-a-b"] == ("a", "b")


def test_leaving_members_out_keeps_the_rest_unchanged():
    p = predictions(np.random.default_rng(0))
    kept = restricted(p, ["b"])
    assert kept.model_names == ["a", "c"]
    np.testing.assert_array_equal(kept.values, p.values[[0, 2]])
    assert restricted(p, []).model_names == p.model_names


def make_artifacts(tmp_path, seeds=(0, 1), datasets=("d1", "d2")):
    rng = np.random.default_rng(1)
    labels = {}
    for name in datasets:
        y = rng.integers(0, 2, 40)
        labels[name] = y
        for seed in seeds:
            folder = tmp_path / f"seed={seed}" / name
            folder.mkdir(parents=True)
            p = predictions(rng, names=("knn_dtw", "rocket", "tsf"))
            np.savez(
                folder / "oof_probabilities.npz",
                values=p.values,
                model_names=np.array(p.model_names),
                classes=p.classes,
                n_folds=5,
            )
            hardness = 1 - p.values[:, np.arange(40), y].mean(axis=0)
            pd.DataFrame(
                {"kDN_dtw": hardness + rng.normal(0, 0.1, 40), "noise": rng.normal(size=40)}
            ).to_csv(folder / "measures.csv", index=False)
    return labels


def test_the_full_pool_ablation_reproduces_the_stored_correlation_and_agrees_with_itself(tmp_path):
    labels = make_artifacts(tmp_path)
    tables, agreement = ablation_rho(tmp_path, ["d1", "d2"], (0, 1), labels.__getitem__)
    assert set(tables) == {"probability", "error"}
    full = tables["probability"]["full"]
    assert full.shape == (2, 2) and full["kDN_dtw"].min() > 0.5
    assert agreement.loc["full"].eq(1.0).all()
    assert (agreement.drop(index="full") <= 1.0).all().all()
    assert set(tables["probability"]) >= {"full", "-knn_dtw", "-rocket-tsf"}


def test_summary_and_condensed_tables_list_the_ablations_asked_for():
    rng = np.random.default_rng(0)
    members = ["knn_dtw", "rocket", "tsf"]
    tables = {
        name: pd.DataFrame(
            rng.uniform(-0.2, 0.8, (6, 4)), columns=["kDN_dtw", "mTLSC", "TKDN", "N2_dtw"]
        )
        for name in ablations(members)
    }
    summary = summarise(tables, focal=("mTLSC", "TKDN"))
    assert {"mTLSC", "best_classic", "best_classic_name"} <= set(summary.columns)
    table = condensed(summary, members)
    assert list(table.index)[:4] == ["full", "-knn_dtw", "-rocket", "-tsf"]
    assert table.index[-1] == "-pair (mean)"

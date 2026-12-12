import pandas as pd
from fake_artifacts import fake_artifacts

from study.analysis.runs import analysis_parser, not_larger_than


def test_every_analysis_takes_artifacts_seeds_and_datasets():
    args = analysis_parser("Some analysis.\n\nMore.").parse_args(
        ["here", "--seeds", "0", "1", "--datasets", "a", "b"]
    )
    assert str(args.artifacts) == "here" and args.seeds == [0, 1] and args.datasets == ["a", "b"]
    assert str(analysis_parser("x").parse_args([]).artifacts) == "artifacts"


def test_datasets_above_the_cap_are_named_and_left_out(tmp_path, capsys):
    names = fake_artifacts(tmp_path, datasets=("small", "big"), seeds=(0,), n=60)
    pd.DataFrame({"probability": range(500), "error": range(500)}).to_csv(
        tmp_path / "seed=0" / "big" / "references.csv", index=False
    )
    assert not_larger_than(tmp_path, names, 0, 100) == ["small"]
    assert "big" in capsys.readouterr().out
    assert not_larger_than(tmp_path, names, 0, 1000) == names

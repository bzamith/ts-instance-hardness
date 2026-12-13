import sys

import pandas as pd
import pytest

from study import parallel

WRITE = (
    "import sys, pathlib;"
    "name, shards, seeds = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3:];"
    "[(shards/name/f'seed={s}'/name).mkdir(parents=True, exist_ok=True) for s in seeds];"
    "[(shards/name/f'seed={s}'/name/f).write_text('x') for s in seeds "
    "for f in ('oof_probabilities.npz', 'measures.csv', 'references.csv')]"
)


def fake(shards, seeds, fail=()):
    def command(name):
        if name in fail:
            return [sys.executable, "-c", "raise SystemExit(3)"]
        return [sys.executable, "-c", WRITE, name, str(shards), *map(str, seeds)]

    return command


def go(tmp_path, names, parallel_jobs=2, fail=(), seeds=(0, 1)):
    shards, logs = tmp_path / "shards", tmp_path / "logs"
    code = parallel.run(
        names, parallel_jobs, fake(shards, seeds, fail), shards, seeds, logs, tmp_path / "none.csv"
    )
    return code, shards, logs


def test_every_dataset_is_run_with_its_own_folder_and_log(tmp_path, capsys):
    code, shards, logs = go(tmp_path, ["a", "b", "c"])
    assert code == 0
    assert all(parallel.outcome(shards, n, (0, 1)) == "done" for n in "abc")
    assert (logs / "a.log").exists()
    assert "3 done" in capsys.readouterr().out


def test_a_finished_dataset_is_not_started_again(tmp_path):
    go(tmp_path, ["a"])
    marker = tmp_path / "shards" / "a" / "seed=0" / "a" / "measures.csv"
    marker.write_text("kept")
    go(tmp_path, ["a", "b"])
    assert marker.read_text() == "kept"


def test_a_crashed_dataset_is_reported_and_makes_the_run_fail(tmp_path, capsys):
    code, _, logs = go(tmp_path, ["a", "bad"], fail=("bad",))
    out = capsys.readouterr().out
    assert code == 1 and "1 failed" in out and "bad" in out and "bad.log" in out


def test_a_skipped_dataset_is_told_apart_from_a_finished_one(tmp_path):
    shards = tmp_path / "shards"
    (shards / "big").mkdir(parents=True)
    pd.Series({"big": "ValueError: n^2 * length = 9e9"}, name="reason").rename_axis(
        "dataset"
    ).to_csv(shards / "big" / "skipped.csv")
    assert parallel.outcome(shards, "big", (0,)).startswith("skipped: ValueError")
    assert parallel.outcome(shards, "other", (0,)) is None


def test_the_weight_of_a_dataset_grows_with_n_squared_times_length(tmp_path):
    inventory = tmp_path / "datasets.csv"
    pd.DataFrame(
        {"n": [10, 100], "length": [10, 10]}, index=pd.Index(["s", "l"], name="dataset")
    ).to_csv(inventory)
    weight = parallel.weights(["s", "l", "unknown"], inventory)
    assert weight["l"] > 50 * weight["s"] and weight["unknown"] == 1.0
    assert parallel.weights(["s"], tmp_path / "missing.csv") == {"s": 1.0}


@pytest.mark.parametrize("width", [20, 40])
def test_the_status_line_is_cut_to_the_terminal_width_ignoring_colour_codes(width):
    line = f"{parallel.GREEN}" + "x" * 100 + f"{parallel.RESET}"
    cut = parallel._fit(line, width)
    visible = cut.replace(parallel.GREEN, "").replace(parallel.RESET, "")
    assert len(visible) == width - 1


def test_the_cheapest_datasets_run_first():
    weight = {"a": 3.0, "b": 1.0, "c": 2.0}

    assert parallel.smallest_first(list(weight), weight) == ["b", "c", "a"]


def test_the_heaviest_datasets_run_last_alone_and_on_all_cores(tmp_path):
    inventory = tmp_path / "inventory.csv"
    pd.DataFrame(
        {"n": [10, 10, 1000], "length": [10, 10, 1000]}, index=["a", "b", "big"]
    ).rename_axis("dataset").to_csv(inventory)
    shards, order = tmp_path / "shards", tmp_path / "order.txt"
    record = (
        "import sys, pathlib;"
        f"open(r'{order}', 'a').write(sys.argv[1] + ' ' + str('--jobs' in sys.argv) + chr(10))"
    )

    def command(name):
        return [sys.executable, "-c", record, name]

    parallel.run(
        ["big", "a", "b"], 2, command, shards, (0,), tmp_path / "logs", inventory, solo_above=1e6
    )

    assert order.read_text().splitlines()[-1] == "big True"
    assert set(order.read_text().splitlines()[:2]) == {"a False", "b False"}

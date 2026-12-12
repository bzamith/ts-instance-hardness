import numpy as np

from tsihm.data import TimeSeriesDataset
from tsihm.data import __main__ as inventory_cli


def test_the_inventory_gives_the_cost_n_squared_times_length(monkeypatch):
    y = np.repeat([0, 1], 15)
    dataset = TimeSeriesDataset("toy", np.zeros((30, 7)), y, np.array([0, 1]))
    monkeypatch.setattr(inventory_cli, "load_ucr", lambda name: dataset)
    table = inventory_cli.inventory(["toy"])
    assert table.loc["toy", "cost"] == 30**2 * 7
    assert list(table.columns) == [
        "n",
        "length",
        "cost",
        "classes",
        "smallest_class",
        "has_missing",
    ]


def test_distance_cost_is_n_squared_times_length_for_numbers_and_columns():
    import pandas as pd

    from tsihm.data import distance_cost

    assert distance_cost(30, 7) == 6300
    sizes = pd.DataFrame({"n": [10, 100], "length": [5, 2]})
    assert distance_cost(sizes["n"], sizes["length"]).tolist() == [500, 20000]

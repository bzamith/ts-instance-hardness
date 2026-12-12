"""``python -m tsihm.data``: size of every dataset of a group (series, length, classes, smallest class).

``cost`` is ``n^2 * length``, how the cost of the distance matrices grows, which is what the study's
inclusion criterion (``--max-cost``) is written in. Loading downloads what is not cached. The table
lets a run be planned before it starts.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from . import add_dataset_arguments, distance_cost, load_ucr, selected_datasets


def inventory(names: Sequence[str]) -> pd.DataFrame:
    rows = []
    for name in names:
        try:
            d = load_ucr(name)
        except Exception as error:  # noqa: BLE001 - one dataset that fails must not hide the others
            rows.append({"dataset": name, "problem": str(error)})
            continue
        rows.append(
            {
                "dataset": name,
                "n": d.n_instances,
                "length": d.length,
                "cost": distance_cost(d.n_instances, d.length),
                "classes": d.n_classes,
                "smallest_class": int(np.bincount(d.y).min()),
                "has_missing": bool(~np.isfinite(d.X).all()),
            }
        )
    return pd.DataFrame(rows).set_index("dataset")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_dataset_arguments(parser)
    parser.add_argument("--out", type=Path, default=None, help="also write the table as csv")
    args = parser.parse_args(argv)
    table = inventory(selected_datasets(args))
    print(table.to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out)


if __name__ == "__main__":
    main()

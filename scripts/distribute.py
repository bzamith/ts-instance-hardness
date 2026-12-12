#!/usr/bin/env python3
"""Splits the datasets of the study between machines of the same type, so each one runs its own list.

    poetry run python scripts/distribute.py --done artifacts        # writes scripts/distribution/machine_<k>.txt

The datasets are dealt out by estimated cost (``n^2 * length``, largest first, always to the machine
with the least so far), so every machine gets about the same work and starts with its largest
datasets. A dataset is never split across machines: its seeds share the seed-independent measures,
which are the costly ones.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tsihm.data import distance_cost

HERE = Path(__file__).parent


def read_inventory(path: Path) -> dict[str, tuple[int, int]]:
    with path.open() as handle:
        return {
            row["dataset"]: (int(row["n"]), int(row["length"]))
            for row in csv.DictReader(handle)
            if row["has_missing"] != "True"
        }


def finished(artifacts: Path, seeds: list[str]) -> set[str]:
    """Datasets with every seed already on disk (what the protocol needs to count it as done)."""
    files = ("oof_probabilities.npz", "measures.csv", "references.csv")
    first = artifacts / f"seed={seeds[0]}"
    names = [p.name for p in first.glob("*/") if p.is_dir()] if first.exists() else []
    return {
        name
        for name in names
        if all((artifacts / f"seed={s}" / name / f).exists() for s in seeds for f in files)
    }


def deal(costs: dict[str, int], machines: int) -> list[list[str]]:
    """Greedy: largest first, always to the machine with the least cost so far."""
    lists: list[list[str]] = [[] for _ in range(machines)]
    load = [0] * machines
    for name in sorted(costs, key=costs.get, reverse=True):
        target = load.index(min(load))
        lists[target].append(name)
        load[target] += costs[name]
    return lists


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inventory", type=Path, default=Path("artifacts/datasets.csv"))
    parser.add_argument(
        "--done", type=Path, default=None, help="artifacts folder: skip finished ones"
    )
    parser.add_argument("--seeds", nargs="+", default=["0", "13", "42", "121", "1050"])
    parser.add_argument("--machines", type=int, default=4)
    parser.add_argument(
        "--max-cost", type=float, default=5e9, help="n^2 * length of the largest dataset kept"
    )
    parser.add_argument("--out", type=Path, default=HERE / "distribution")
    args = parser.parse_args()

    inventory = read_inventory(args.inventory)
    if args.done:
        inventory = {k: v for k, v in inventory.items() if k not in finished(args.done, args.seeds)}
    cost = {name: distance_cost(n, length) for name, (n, length) in inventory.items()}
    excluded = {name: c for name, c in cost.items() if c > args.max_cost}
    cost = {name: c for name, c in cost.items() if c <= args.max_cost}

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.txt"):
        old.unlink()
    (args.out / "excluded.csv").write_text(
        "dataset,n_squared_times_length\n"
        + "".join(f"{name},{c}\n" for name, c in sorted(excluded.items(), key=lambda kv: kv[1]))
    )
    print(f"excluded (n^2 * length > {args.max_cost:.0e}): {len(excluded)} datasets")
    total = sum(cost.values())
    for index, names in enumerate(deal(cost, args.machines), start=1):
        (args.out / f"machine_{index}.txt").write_text("\n".join(names) + "\n")
        share = sum(cost[n] for n in names) / total
        print(
            f"machine_{index}.txt: {len(names):2d} datasets, {share:.0%} of the cost; largest: {', '.join(names[:3])}"
        )


if __name__ == "__main__":
    main()

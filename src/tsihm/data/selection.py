"""Choosing which datasets a command works on, shared by every entry point."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .loading import DATASETS, distance_cost


def add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    """``--datasets``: explicit names; by default every dataset of the study."""
    parser.add_argument("--datasets", nargs="+", default=None, help="names; default: all")


def selected_datasets(args: argparse.Namespace) -> list[str]:
    return list(args.datasets) if args.datasets else list(DATASETS)


def add_dataset_filter(parser: argparse.ArgumentParser) -> None:
    """``--datasets`` for an analysis: by default every dataset finished in the artifacts."""
    parser.add_argument("--datasets", nargs="+", default=None, help="names; default: all finished")


def smallest_first(datasets: Sequence[str], inventory: Path) -> list[str]:
    """``datasets`` ordered by the cost of the protocol, cheapest first, from the inventory file.

    The measures built on distance matrices grow with the square of the number of series and with
    their length, so ``n^2 * length`` ranks the datasets well enough: the small ones finish (and show
    a problem) early, and an interrupted run has the most datasets done. Without an inventory, or for
    a dataset missing from it, the given order is kept (the latter after the others).
    """
    if not inventory.exists():
        return list(datasets)
    sizes = pd.read_csv(inventory, index_col=0)
    cost = distance_cost(sizes["n"], sizes["length"]).to_dict()
    return sorted(datasets, key=lambda name: cost.get(name, float("inf")))


def skipped(artifacts: Path) -> set[str]:
    """Datasets the experiment skipped or failed on, from ``skipped.csv``."""
    path = artifacts / "skipped.csv"
    return set(pd.read_csv(path, index_col=0).index) if path.exists() else set()


def completed(artifacts: Path, datasets: Sequence[str] | None, seeds: Sequence[int]) -> list[str]:
    """The datasets that have a finished run for every seed (stored probabilities and measures).

    With ``datasets=None`` every dataset folder of the first seed is considered. Datasets can be
    skipped or fail in the experiment (too small a class, too many series, no memory), so the
    analyses read from disk which ones actually ran, and leave out those listed in ``skipped.csv``.
    """
    if datasets is None:
        datasets = sorted(
            (p.name for p in (artifacts / f"seed={seeds[0]}").glob("*/") if p.is_dir()),
            key=str.lower,
        )
    required = ("oof_probabilities.npz", "measures.csv", "references.csv")
    left_out = skipped(artifacts)
    return [
        name
        for name in datasets
        if name not in left_out
        and all(
            all((artifacts / f"seed={seed}" / name / file).exists() for file in required)
            for seed in seeds
        )
    ]

"""``python -m study.paper``: writes ``paper/generated/*.tex`` and ``paper/figures/*.pdf``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from study.paper.figures import Figures
from study.paper.tables import Paper
from study.settings import ROOT, SEEDS
from tsihm.data import add_dataset_filter, completed


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT, help="artifacts root")
    parser.add_argument("--paper", type=Path, default=Path("paper"), help="folder of main.tex")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    args = parser.parse_args(argv)

    datasets = completed(args.artifacts, args.datasets, args.seeds)
    Paper(args.artifacts, args.paper / "generated", args.seeds, datasets).run()
    Figures(args.artifacts, args.paper / "figures", args.seeds, datasets).run()


if __name__ == "__main__":
    main()

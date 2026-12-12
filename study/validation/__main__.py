"""``python -m study.validation factors`` (the synthetic experiment) and ``... localisation``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from study.progress import configure_logging
from study.settings import SEEDS
from study.validation.localisation import local_conflict_detection, localisation_grid
from study.validation.study import factor_study, factor_table, trends
from tsihm.measures.classic import classic_measures
from tsihm.measures.temporal import MultiScaleTemporalKDN, MultiScaleTemporalLSC, TemporalKDN


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("localisation", "factors"):
        command = sub.add_parser(name)
        command.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
        command.add_argument(
            "--out", type=Path, default=Path("artifacts"), help="same root as the real experiment"
        )
    sub.choices["factors"].add_argument("--fast", action="store_true", help="three-member pool")
    args = parser.parse_args(argv)
    configure_logging()
    root = args.out / "synthetic"
    root.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    if args.command == "localisation":
        grid = localisation_grid(seeds=args.seeds)
        grid.to_csv(root / "localisation_grid.csv", index=False)
        print("\nLocalisation AUC of the profile (rows: conflict width; columns: window fraction)")
        for name, block in grid.groupby("profile"):
            table = block.pivot(index="conflict_width", columns="window_fraction", values="auc")
            print(f"\n{name}\n", table.round(2))
        panel = classic_measures(names=("kDN", "N2", "LSC")) + [
            TemporalKDN(),
            MultiScaleTemporalKDN(),
            MultiScaleTemporalLSC(),
        ]
        detection = local_conflict_detection(panel, seeds=args.seeds)
        detection.to_csv(root / "conflict_detection.csv")
        print("\nAUC for flagging the hybrid series (rows: measure; columns: conflict width)\n")
        print(detection.round(2))
    else:
        results = factor_study(root, seeds=args.seeds, fast=args.fast)
        results.to_csv(root / "factor_study.csv", index=False)
        for reference in ("probability", "error"):
            table = trends(results, reference)
            table.to_csv(root / f"factor_trends_{reference}.csv", index=False)
            print(f"\n=== reference: {reference} ===")
            for factor in table["factor"].unique():
                print(f"\n{factor}\n", factor_table(table, factor).round(2).to_string())


if __name__ == "__main__":
    main()

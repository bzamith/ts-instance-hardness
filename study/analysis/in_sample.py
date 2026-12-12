"""Do the conclusions survive without the measures that are fitted on the series they score?

The classical tree measures (DS, DCP, TD_P, TD_U), the class likelihoods (CL, CLD) and the overlap
measures (F1-F4) are defined in sample: a model is fitted on every series and each series is then
scored by it, so the model may have memorised its label. That is the published definition, and it is
kept, but it makes them unequal to the measures that are leave-one-out or cross-fitted. Their
temporal variants (``DS_shapelet``, ``CL_catch22``, ...) are in sample too.

This reruns the comparison of the report with all of them taken out. If the proposed measures still
beat the strongest classical measure, the result does not hang on them; that shows robustness to
dropping these families, not that the bias is irrelevant in general. Measures that are not listed
here were not audited for the same problem.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from study.analysis.report import compare
from study.settings import ROOT, SEEDS
from tsihm.reference import REFERENCES

#: Measures fitted on every series and scored on the same series; variants carry a ``_suffix``.
IN_SAMPLE = ("DS", "DCP", "TD_P", "TD_U", "CL", "CLD", "F1", "F2", "F3", "F4")


def is_in_sample(name: str) -> bool:
    return any(name == stem or name.startswith(f"{stem}_") for stem in IN_SAMPLE)


def without_in_sample(columns: Iterable[str]) -> list[str]:
    return [c for c in columns if not is_in_sample(c)]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), help="unused")
    args = parser.parse_args(argv)

    out = args.artifacts / "in_sample"
    out.mkdir(parents=True, exist_ok=True)
    for reference in REFERENCES:
        path = args.artifacts / f"correlation_{reference}.csv"
        if not path.exists():
            continue
        table = pd.read_csv(path, index_col=0)
        kept = table[without_in_sample(table.columns)]
        print(
            f"\n{'=' * 8} reference: {reference}: {table.shape[1] - kept.shape[1]} in-sample measures removed {'=' * 8}"
        )
        results = compare(kept)
        results["summary"].to_csv(out / f"summary_{reference}.csv")
        print(results["summary"].head(15).round(3).to_string())
        if "vs_classic" in results:
            results["vs_classic"].to_csv(out / f"vs_classic_{reference}.csv")
            print(
                "\nTS-IHM vs strongest remaining classical measure (leave-one-out), Wilcoxon + Holm:"
            )
            print(results["vs_classic"].head(15).round(3).to_string())


if __name__ == "__main__":
    main()

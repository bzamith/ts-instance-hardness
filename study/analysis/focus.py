"""Which measures the focused analyses are about, read from the results rather than fixed in advance.

The best proposed measure and the strongest classical one are known only once the main experiment
has run. Choosing them by mean rho on the same datasets they are then described on flatters the
choice, so the focused analyses (sensitivity, meta-analysis) are descriptive: the inference stays in
the report, where every challenger is tested against a classical measure chosen leave-one-out.
"""

from __future__ import annotations

import pandas as pd

from study.analysis.report import families
from tsihm.evaluation.statistics import leave_one_out_best
from tsihm.reference import REFERENCES

#: The reference the choice is made on; the others are reported for the same measures.
PRIMARY = REFERENCES[0]
#: The local score inside the windows of each family of window measures.
WINDOW_FAMILIES = {"kdn": "mTKDN", "lsc": "mTLSC", "n2": "mTN2"}


def _of_family(table: pd.DataFrame, wanted: tuple[str, ...]) -> list[str]:
    group = families(table.columns)
    return [c for c in table if group.get(c) in wanted and table[c].notna().any()]


def strongest_classic(table: pd.DataFrame) -> str:
    """The classical measure with the highest mean rho."""
    return table[_of_family(table, ("classic",))].mean().idxmax()


def best_proposed(table: pd.DataFrame) -> str:
    """The TS-IHM or proposed measure with the highest mean rho."""
    return table[_of_family(table, ("raw", "transformed"))].mean().idxmax()


def best_window_family(table: pd.DataFrame) -> str:
    """``kdn``, ``lsc`` or ``n2``: the window measure (DTW inside the windows) with the highest mean rho."""
    present = {kind: name for kind, name in WINDOW_FAMILIES.items() if name in table}
    return max(present, key=lambda kind: table[present[kind]].mean())


def gain_over_classic(table: pd.DataFrame, measure: str) -> pd.Series:
    """Per dataset, ``measure`` minus the classical measure that is best on the other datasets."""
    return table[measure] - leave_one_out_best(table, _of_family(table, ("classic",)))

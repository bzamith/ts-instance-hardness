"""How well each cheap measure recovers the hardness ranking of the pool."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .statistics import FriedmanNemenyi, friedman_nemenyi


def spearman_against_reference(measures: pd.DataFrame, reference: np.ndarray) -> pd.Series:
    """Spearman rho of each measure with the reference on one dataset.

    A constant measure gives ``NaN`` instead of an error, so one degenerate column does not lose
    the dataset.
    """
    reference = np.asarray(reference, dtype=float).ravel()
    if len(reference) != len(measures):
        raise ValueError(
            f"reference has {len(reference)} values but measures has {len(measures)} rows"
        )

    rho = {}
    for name in measures.columns:
        column = measures[name].to_numpy(float)
        degenerate = np.isnan(column).any() or np.ptp(column) == 0 or np.ptp(reference) == 0
        rho[name] = np.nan if degenerate else float(spearmanr(column, reference).statistic)
    return pd.Series(rho)


@dataclass(frozen=True)
class CorrelationStudy:
    """Spearman rho of every measure on every dataset (rows: datasets, columns: measures)."""

    table: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        """Mean, spread, worst case and wins per measure, best mean first.

        The worst case deserves a second look: a high mean with a terrible minimum is not a
        usable general-purpose proxy.
        """
        best = (
            self.table.dropna(how="all")
            .idxmax(axis=1)
            .value_counts()
            .reindex(self.table.columns, fill_value=0)
        )
        return pd.DataFrame(
            {
                "mean_rho": self.table.mean(),
                "sd": self.table.std(),
                "worst": self.table.min(),
                "wins": best,
            }
        ).sort_values("mean_rho", ascending=False)

    def ranks(self, alpha: float = 0.05) -> FriedmanNemenyi:
        """Friedman test with Nemenyi post-hoc over datasets, on the complete columns."""
        complete = self.table.dropna(axis=1)
        # friedman_nemenyi wants smaller-is-better; a larger rho is better, so negate it.
        return friedman_nemenyi(-complete, alpha=alpha)

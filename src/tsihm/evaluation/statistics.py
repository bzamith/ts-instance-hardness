"""Tests for comparing measures over datasets (Demsar, 2006)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import f as f_distribution
from scipy.stats import friedmanchisquare, studentized_range, wilcoxon


@dataclass(frozen=True)
class FriedmanNemenyi:
    """Friedman test (Iman-Davenport form) with the Nemenyi critical difference.

    Two methods differ significantly when their average ranks differ by more than
    ``critical_difference``.
    """

    average_ranks: pd.Series
    statistic: float
    p_value: float
    critical_difference: float
    n_blocks: int
    n_methods: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def friedman_nemenyi(scores: pd.DataFrame, alpha: float = 0.05) -> FriedmanNemenyi:
    """Rank methods over blocks. ``scores``: rows are blocks, columns methods, smaller is better."""
    n_blocks, n_methods = scores.shape
    if n_methods < 3:
        raise ValueError(f"the Friedman test needs at least 3 methods, got {n_methods}")
    if n_blocks < 2:
        raise ValueError("at least 2 blocks (rows) are needed")

    average_ranks = scores.rank(axis=1).mean(axis=0).sort_values()
    chi2 = float(friedmanchisquare(*[scores[c].to_numpy() for c in scores.columns]).statistic)

    denominator = n_blocks * (n_methods - 1) - chi2
    if denominator <= 0:  # unanimous ordering: as decisive a rejection as there is
        statistic, p_value = float("inf"), 0.0
    else:
        statistic = (n_blocks - 1) * chi2 / denominator
        p_value = float(
            f_distribution.sf(statistic, n_methods - 1, (n_methods - 1) * (n_blocks - 1))
        )

    q_alpha = studentized_range.ppf(1 - alpha, n_methods, np.inf) / np.sqrt(2)
    critical = float(q_alpha * np.sqrt(n_methods * (n_methods + 1) / (6 * n_blocks)))
    return FriedmanNemenyi(average_ranks, float(statistic), p_value, critical, n_blocks, n_methods)


def holm_adjust(p_values) -> np.ndarray:
    """Holm step-down adjustment, controlling the family-wise error rate."""
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    stepped = np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted


def rank_biserial(differences) -> float:
    """Matched-pairs rank-biserial correlation, the effect size of the Wilcoxon test."""
    differences = np.asarray(differences, dtype=float)
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = pd.Series(np.abs(nonzero)).rank().to_numpy()
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum())


def wilcoxon_p(differences) -> float:
    """Two-sided Wilcoxon signed-rank p-value; 1 when every difference is zero."""
    differences = pd.Series(differences).dropna().to_numpy(float)
    if len(differences) == 0 or np.allclose(differences, 0):
        return 1.0
    return float(wilcoxon(differences, alternative="two-sided").pvalue)


def paired_comparison(table: pd.DataFrame, challengers: list[str], baseline: str) -> pd.DataFrame:
    """Each challenger against one baseline over datasets, Holm-corrected across challengers.

    ``table``: rows are datasets, columns measures, values rho (larger is better).
    """
    rows = []
    for name in challengers:
        difference = (table[name] - table[baseline]).dropna()
        rows.append(
            {
                "measure": name,
                "mean_diff": difference.mean(),
                "median_diff": difference.median(),
                "wins": int((difference > 0).sum()),
                "losses": int((difference < 0).sum()),
                "rank_biserial": rank_biserial(difference),
                "p": wilcoxon_p(difference),
            }
        )
    result = pd.DataFrame(rows).set_index("measure")
    result["p_holm"] = holm_adjust(result["p"])
    return result


def leave_one_out_best(table: pd.DataFrame, candidates: list[str]) -> pd.Series:
    """Value, on each dataset, of the candidate that is best on the *other* datasets.

    Picking the strongest baseline by its mean over all datasets and then testing on those same
    datasets hands the baseline its own selection luck. Here each dataset is judged against the
    candidate chosen without looking at it.

    A candidate is undefined (``NaN``) on a dataset where it is constant. Means over the other
    datasets skip those, and only candidates defined on the held-out dataset can be chosen for
    it, so no dataset is lost to a degenerate baseline.
    """
    subset = table[candidates]
    total, count = subset.sum(), subset.notna().sum()
    chosen = {}
    for index in subset.index:
        row = subset.loc[index]
        others = (total - row.fillna(0)) / (count - row.notna()).replace(0, np.nan)
        usable = others[row.notna()]
        chosen[index] = row[usable.idxmax()] if usable.notna().any() else np.nan
    return pd.Series(chosen)

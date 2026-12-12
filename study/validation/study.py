"""The synthetic experiment: the protocol of the real datasets, on controlled conditions.

It is a separate experiment, as in the multi-target protocol. Each condition of
:func:`~study.validation.synthetic_settings` is generated, then goes through exactly the steps of a
real dataset (:func:`study.experiment.run_dataset`): the pool's out-of-fold probabilities, the
references, every measure, the correlation of each measure with each reference. Artifacts go under
their own directory and conditions are interventions, not datasets, so they are never pooled with the
real ones in a test.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from study.experiment import run_dataset
from study.progress import Progress
from study.settings import SEEDS
from study.validation.synthetic import (
    FACTOR_LEVELS,
    SyntheticSetting,
    make_controlled_tsc,
    synthetic_settings,
)
from tsihm.data import TimeSeriesDataset


def factor_study(
    out_dir: Path,
    settings: Sequence[SyntheticSetting] | None = None,
    seeds: Sequence[int] = SEEDS,
    fast: bool = False,
) -> pd.DataFrame:
    """Long table: one row per condition, seed, reference and measure.

    Artifacts of every condition and seed are written to ``out_dir`` and reused on a later call, so
    an interrupted study resumes and a finished one is read back without recomputing. The seed
    drives the generated data as well as the folds and the stochastic learners.
    """
    rows = []
    settings = settings or synthetic_settings()
    progress = Progress(len(settings) * len(seeds), "synthetic")
    for setting in settings:
        for seed in seeds:
            X, y, _ = make_controlled_tsc(setting, seed)
            dataset = TimeSeriesDataset(setting.name, X, y, np.unique(y))
            rho = run_dataset(dataset, seed, out_dir, fast)
            for reference in rho.columns:
                rows += [
                    {
                        "condition": setting.name,
                        "seed": seed,
                        "reference": reference,
                        "measure": measure,
                        "rho": value,
                    }
                    for measure, value in rho[reference].items()
                ]
            progress.step(f"{setting.name} seed {seed}")
    return pd.DataFrame(rows)


def factor_table(table: pd.DataFrame, factor: str) -> pd.DataFrame:
    """The rows of one factor from :func:`trends`, with only the columns of its own levels.

    :func:`trends` returns every factor in one frame, so the columns of the other factors' levels are
    empty on these rows. The trend comes first, then the levels in increasing order.
    """
    block = table[table["factor"] == factor].set_index("measure").drop(columns="factor")
    levels = [str(level) for level in FACTOR_LEVELS[factor] if str(level) in block.columns]
    return block[["trend", *levels]]


def trends(results: pd.DataFrame, reference: str = "probability") -> pd.DataFrame:
    """Mean rho of each measure at every level of each factor, with its Spearman trend.

    ``trend`` is the correlation between the level of the factor and the measure's rho: negative
    means the measure loses ground as that factor grows. The base condition belongs to every factor.

    A measure that gives every series the same score has no rank correlation: it says nothing about
    the reference, so its rho in that condition is taken as 0 (an easy condition leaves trees pure
    and neighbourhoods error-free). A measure that is constant in every condition, as the class
    balance ones are on balanced classes, is left out.
    """
    data = results[results["reference"] == reference]
    mean = data.groupby(["condition", "measure"])["rho"].mean().unstack("measure")
    mean = mean.dropna(axis="columns", how="all").fillna(0.0)
    rows = []
    for factor, levels in FACTOR_LEVELS.items():
        names = [
            f"{factor}={level}" if f"{factor}={level}" in mean.index else "base" for level in levels
        ]
        block = mean.loc[names]
        for measure in block.columns:
            column = block[measure].to_numpy()
            trend = (
                float(spearmanr(levels, column).statistic)
                if np.ptp(column) > 0 and not np.isnan(column).any()
                else np.nan
            )
            rows.append(
                {
                    "factor": factor,
                    "measure": measure,
                    "trend": trend,
                    **{str(level): value for level, value in zip(levels, column, strict=True)},
                }
            )
    return pd.DataFrame(rows)

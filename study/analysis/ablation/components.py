"""Which design choice of mTLSC, the strongest measure, earns its place?

mTLSC computes the local set cardinality of DTW-aligned windows at four scales and blends the peak
and the mean of each profile. Each variant here changes one choice and is scored against the same
references as the full measure: a single scale, only short or only long scales, the peak alone,
the mean alone, N2 in place of LSC. Profiles are computed once per scale and shared between the
variants, and each dataset's scores are kept on disk so an interrupted run resumes.

The measure does not depend on the seed, so its scores are correlated with the references of every
seed and averaged, as in the main experiment.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from study.analysis.runs import rho_by_variant
from study.settings import ROOT, SEEDS
from tsihm.data import DATASETS, add_dataset_filter, completed, load_ucr
from tsihm.evaluation.statistics import paired_comparison
from tsihm.measures.temporal.neighborhood.multiscale_tkdn import window_sizes
from tsihm.measures.temporal.neighborhood.multiscale_tlsc import MultiScaleTemporalLSC

FRACTIONS = (0.05, 0.10, 0.20, 0.40)

#: variant -> (local measure, fractions, alpha)
VARIANTS: dict[str, tuple[str, tuple[float, ...], float]] = {
    "full": ("lsc", FRACTIONS, 0.5),
    "scale 0.05": ("lsc", (0.05,), 0.5),
    "scale 0.10": ("lsc", (0.10,), 0.5),
    "scale 0.20": ("lsc", (0.20,), 0.5),
    "scale 0.40": ("lsc", (0.40,), 0.5),
    "short scales": ("lsc", (0.05, 0.10), 0.5),
    "long scales": ("lsc", (0.20, 0.40), 0.5),
    "mean only (alpha 0)": ("lsc", FRACTIONS, 0.0),
    "peak only (alpha 1)": ("lsc", FRACTIONS, 1.0),
    "N2 instead of LSC": ("n2", FRACTIONS, 0.5),
}


def variant_scores(X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Score of every variant on one dataset, one column per variant."""
    profiles: dict[tuple[str, int], np.ndarray] = {}
    measures = {kind: MultiScaleTemporalLSC(local_measure=kind) for kind in ("lsc", "n2")}

    def profile(kind: str, window: int) -> np.ndarray:
        if (kind, window) not in profiles:
            profiles[kind, window] = measures[kind].profile_at(X, y, window)
        return profiles[kind, window]

    scores = {}
    for name, (kind, fractions, alpha) in VARIANTS.items():
        blender = MultiScaleTemporalLSC(fractions, alpha, kind)
        scores[name] = blender.blend(
            [profile(kind, window) for window in window_sizes(X.shape[1], fractions)]
        )
    return pd.DataFrame(scores)


def component_rho(
    artifacts: Path,
    datasets: Sequence[str] = DATASETS,
    seeds: Sequence[int] = SEEDS,
    load: Callable[[str], tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Spearman rho of each variant, per reference (rows: datasets, columns: variants)."""
    load = load or (lambda name: (lambda d: (d.X, d.y))(load_ucr(name)))
    return rho_by_variant(
        artifacts, artifacts / "ablation_components", datasets, seeds, variant_scores, load
    )


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Mean rho of each variant and its paired difference to the full measure, Holm-corrected."""
    versus = paired_comparison(table, [c for c in table if c != "full"], "full")
    summary = pd.DataFrame({"mean_rho": table.mean(), "worst": table.min()})
    return summary.join(versus[["mean_diff", "wins", "losses", "p_holm"]]).sort_values(
        "mean_rho", ascending=False
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    args = parser.parse_args(argv)

    datasets = completed(args.artifacts, args.datasets, args.seeds)
    for kind, table in component_rho(args.artifacts, datasets, args.seeds).items():
        summary = summarise(table)
        summary.to_csv(args.artifacts / f"ablation_components_{kind}.csv")
        print(f"\n{'=' * 8} reference: {kind} {'=' * 8}\n{summary.round(3).to_string()}")


if __name__ == "__main__":
    main()

"""Writes the figures of ``paper/main.tex`` (vector PDFs) from the artifacts of an experiment."""

from __future__ import annotations

import argparse
import glob
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from study.analysis.report import compare  # noqa: E402
from study.paper.tables import AXIS_LABEL, FAMILY_OF_MEMBER, LEVEL_FACTORS  # noqa: E402
from study.settings import ROOT, SEEDS  # noqa: E402
from study.validation.study import factor_table, trends  # noqa: E402
from tsihm.data import add_dataset_filter, completed, load_ucr  # noqa: E402
from tsihm.evaluation.statistics import leave_one_out_best  # noqa: E402

COLORS = {"classic": "#1b6ca8", "raw": "#d95f02", "transformed": "#7570b3"}
FOCAL = ("mTLSC", "Consensus_LSC", "mTKDN", "kDN_dtw", "LSC_dtw", "RidgeLOO")
SYNTHETIC = ("mTLSC", "mTKDN", "kDN_dtw", "LSC_dtw", "RidgeLOO")
WIDTH = 6.4  # inches, the text width of the paper

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "figure.dpi": 150,
        "pdf.fonttype": 42,
    }
)


class Figures:
    def __init__(self, root: Path, out: Path, seeds: Sequence[int], datasets: Sequence[str]):
        self.root, self.out, self.seeds, self.datasets = root, out, tuple(seeds), tuple(datasets)
        self.a = root
        self.out.mkdir(parents=True, exist_ok=True)
        self.corr = {
            k: pd.read_csv(self.a / f"correlation_{k}.csv", index_col=0)
            for k in ("probability", "error")
        }
        self.cmp = {k: compare(t) for k, t in self.corr.items()}
        self.family = self.cmp["probability"]["summary"]["family"].to_dict()
        self.rho = {k: self.cmp[k]["summary"]["mean_rho"] for k in self.corr}

    def save(self, fig: plt.Figure, name: str) -> None:
        fig.savefig(self.out / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    def runs(self, pattern: str) -> pd.DataFrame:
        """One column per run (dataset x seed) of the timing files matching ``pattern``."""
        frames = {}
        for path in glob.glob(str(self.a / pattern)):
            parts = Path(path).parts
            frames[(parts[-2], parts[-3])] = pd.read_csv(path, index_col=0).iloc[:, 0]
        return pd.DataFrame(frames)

    # --- results ----------------------------------------------------------------------------

    def ranking(self, top: int = 25) -> None:
        names = list(self.rho["probability"].sort_values(ascending=False).index[:top])[::-1]
        fig, ax = plt.subplots(figsize=(WIDTH, 0.2 * top + 0.9))
        y = np.arange(len(names))
        ax.barh(
            y,
            [self.rho["probability"][m] for m in names],
            color=[COLORS[self.family[m]] for m in names],
            height=0.7,
        )
        ax.scatter(
            [self.rho["error"].get(m, np.nan) for m in names],
            y,
            marker="D",
            s=14,
            color="black",
            zorder=3,
            label="error reference",
        )
        ax.set_yticks(y, names)
        ax.set_xlabel(r"mean Spearman $\rho$ with the reference (17 datasets, 5 seeds)")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
        ax.legend(
            [*handles, ax.collections[0]],
            [*(AXIS_LABEL[k] for k in COLORS), "error reference"],
            loc="lower right",
        )
        ax.grid(axis="y", visible=False)
        self.save(fig, "ranking")

    def datasets_scatter(self) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharex=True, sharey=True)
        for ax, kind in zip(axes, ("probability", "error"), strict=True):
            table = self.corr[kind]
            classic = [c for c in table if self.family.get(c) == "classic"]
            baseline = leave_one_out_best(table, classic)
            for name, marker in (("mTLSC", "o"), ("kDN_msm", "s")):
                ax.scatter(
                    baseline,
                    table[name],
                    s=22,
                    marker=marker,
                    label=name,
                    alpha=0.85,
                    edgecolor="white",
                    linewidth=0.4,
                )
            ax.plot([0, 1], [0, 1], color="gray", lw=0.8)
            ax.set_title(f"{kind} reference")
            ax.set_xlabel(r"strongest classical measure ($\rho$, leave-one-out)")
            ax.set_xlim(0, 0.95)
            ax.set_ylim(0, 0.95)
            ax.set_aspect("equal")
        axes[0].set_ylabel(r"measure $\rho$")
        axes[0].legend(loc="upper left")
        fig.tight_layout()
        self.save(fig, "datasets_scatter")

    def distribution(self) -> None:
        fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
        data = [self.corr["probability"][m].dropna() for m in FOCAL]
        parts = ax.boxplot(
            data, vert=True, patch_artist=True, widths=0.55, medianprops={"color": "black"}
        )
        for box, name in zip(parts["boxes"], FOCAL, strict=True):
            box.set(facecolor=COLORS[self.family[name]], alpha=0.75, linewidth=0.6)
        for i, values in enumerate(data, start=1):
            ax.scatter(
                np.full(len(values), i) + np.linspace(-0.18, 0.18, len(values)),
                values,
                s=6,
                color="black",
                alpha=0.45,
                zorder=3,
            )
        ax.set_xticks(range(1, len(FOCAL) + 1), FOCAL, rotation=20)
        ax.set_ylabel(r"$\rho$ per dataset (probability reference)")
        self.save(fig, "distribution")

    def adaptation(self) -> None:
        pairs = [
            (m, f"{m}_euclidean", f"{m}_dtw")
            for m in ("kDN", "N1", "N2", "LSC", "LSR", "Harmfulness", "Usefulness")
        ]
        flat = [
            ("DS", "DS_PTree"),
            ("DCP", "DCP_PTree"),
            ("TD_U", "TD_U_PTree"),
            ("CLD", "CLD_window"),
            ("F1", "F1_catch22"),
            ("F2", "F2_catch22"),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), gridspec_kw={"width_ratios": [7, 6]})
        rho = self.rho["probability"]
        x = np.arange(len(pairs))
        axes[0].bar(x - 0.2, [rho[e] for _, e, _ in pairs], 0.4, color="#9ab7d3", label="Euclidean")
        axes[0].bar(
            x + 0.2, [rho[d] for _, _, d in pairs], 0.4, color=COLORS["classic"], label="DTW"
        )
        axes[0].set_xticks(x, [m for m, _, _ in pairs], rotation=30)
        axes[0].set_ylabel(r"mean $\rho$ (probability reference)")
        axes[0].set_title("Neighbourhood: distance")
        axes[0].legend()
        x = np.arange(len(flat))
        axes[1].bar(x - 0.2, [rho[a] for a, _ in flat], 0.4, color="#9ab7d3", label="flat")
        axes[1].bar(
            x + 0.2,
            [rho[b] for _, b in flat],
            0.4,
            color=COLORS["transformed"],
            label="best temporal version",
        )
        axes[1].set_xticks(x, [a for a, _ in flat], rotation=30)
        axes[1].set_title("Tree, likelihood, overlap: representation")
        axes[1].set_ylim(0, 0.56)
        axes[1].legend(loc="upper left")
        fig.tight_layout()
        self.save(fig, "adaptation")

    def pool_ablation(self) -> None:
        agree = pd.read_csv(self.a / "ablation_reference_agreement.csv", index_col=0)
        summary = {
            k: pd.read_csv(self.a / f"ablation_summary_{k}.csv", index_col=0)
            for k in ("probability", "error")
        }
        labels = [
            "full",
            *[i for i in summary["probability"].index if i.count("-") == 1],
            "-knn_dtw-rocket",
        ]
        nice = [
            "full" if name == "full" else "\u2212" + name[1:].replace("-", "\n\u2212")
            for name in labels
        ]
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True)
        x = np.arange(len(labels))
        for ax, kind in zip(axes, ("probability", "error"), strict=True):
            table = summary[kind].loc[labels]
            ax.plot(x, table["mTLSC"], "o-", color=COLORS["raw"], label="mTLSC")
            ax.plot(
                x,
                table["best_classic"].astype(float),
                "s-",
                color=COLORS["classic"],
                label="best classical",
            )
            ax.set_xticks(x, nice, rotation=40, ha="right")
            ax.set_title(f"{kind} reference")
        axes[0].set_ylabel(r"mean $\rho$")
        axes[0].legend()
        fig.tight_layout()
        self.save(fig, "pool_ablation")
        self.agreement = agree

    def components(self) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), sharey=True)
        for ax, kind in zip(axes, ("probability", "error"), strict=True):
            table = pd.read_csv(self.a / f"ablation_components_{kind}.csv", index_col=0)
            table = table.sort_values("mean_rho")
            full = table.loc["full", "mean_rho"]
            ax.hlines(table.index, full, table["mean_rho"], color="#b0b0b0", lw=1.2)
            ax.scatter(
                table["mean_rho"],
                table.index,
                s=26,
                zorder=3,
                color=[COLORS["raw"] if v == "full" else "#4d4d4d" for v in table.index],
            )
            ax.axvline(full, color=COLORS["raw"], lw=0.7, ls="--")
            ax.margins(x=0.08)
            ax.set_title(f"{kind} reference")
            ax.set_xlabel(r"mean $\rho$")
            ax.grid(axis="y", visible=False)
        axes[1].tick_params(labelleft=False)
        fig.tight_layout()
        self.save(fig, "components")

    def synthetic(self) -> None:
        study = pd.read_csv(self.root / "synthetic" / "factor_study.csv")
        table = trends(study, "probability")
        fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.2), sharey=True)
        for ax, factor in zip(axes.ravel(), LEVEL_FACTORS, strict=True):
            block = factor_table(table, factor).drop(columns="trend")
            levels = [float(c) for c in block.columns]
            for name in SYNTHETIC:
                style = "-" if name in ("mTLSC", "kDN_dtw", "RidgeLOO") else "--"
                ax.plot(
                    levels,
                    block.loc[name].astype(float),
                    style,
                    marker="o",
                    ms=3,
                    color=self.colour_of(name),
                    label=name,
                    lw=1.2,
                )
            ax.set_title(factor.replace("_", " "))
            ax.set_xticks(levels, [f"{v:g}" for v in levels])
        axes[0, 0].set_ylabel(r"mean $\rho$")
        axes[1, 0].set_ylabel(r"mean $\rho$")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        self.save(fig, "synthetic")

    def colour_of(self, name: str) -> str:
        palette = {
            "mTLSC": "#d95f02",
            "mTKDN": "#e6ab02",
            "kDN_dtw": "#1b6ca8",
            "LSC_dtw": "#7fa8cf",
            "RidgeLOO": "#1b9e77",
            "Hybrid_N2": "#7570b3",
        }
        return palette[name]

    def detection(self) -> None:
        data = pd.read_csv(self.root / "synthetic" / "conflict_detection.csv", index_col=0)
        fig, ax = plt.subplots(figsize=(WIDTH * 0.7, 2.8))
        x = [float(c) for c in data.columns]
        for name in data.index:
            temporal = name in ("TKDN", "mTKDN", "mTLSC")
            ax.plot(
                x,
                data.loc[name],
                "-o" if temporal else "--",
                ms=3,
                lw=1.4 if temporal else 1,
                color=COLORS["raw"] if temporal else COLORS["classic"],
                alpha=1 if temporal else 0.55,
                label=name,
            )
        ax.axhline(0.5, color="gray", lw=0.7)
        ax.set_xlabel("conflict width (fraction of the series)")
        ax.set_ylabel("AUC for flagging the hybrid series")
        ax.set_ylim(0.45, 1.03)
        ax.legend(ncol=3, loc="lower right", fontsize=6.5, frameon=False)
        self.save(fig, "detection")

    # --- cost -------------------------------------------------------------------------------

    def pool_cost(self) -> None:
        pool = self.runs("seed=*/*/pool_timings.csv")
        per_seed = pool.sum(axis=1) / len(self.seeds) / 60
        order = per_seed.sort_values().index
        fig, ax = plt.subplots(figsize=(WIDTH * 0.55, 2.6))
        ax.barh(
            [f"{m} ({FAMILY_OF_MEMBER[m]})" for m in order],
            per_seed[order],
            color="#4d4d4d",
            height=0.65,
        )
        ax.set_xlabel("minutes per seed (17 datasets, folds and calibration included)")
        ax.set_xscale("log")
        ax.grid(axis="y", visible=False)
        for i, v in enumerate(per_seed[order]):
            ax.annotate(
                f"{v:.0f}",
                (v, i),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=7,
            )
        self.save(fig, "pool_cost")

    def measure_cost(self, top: int = 20) -> None:
        times = self.runs("seed=*/*/timings.csv").sum(axis=1) / len(self.seeds) / 60
        top_names = times.sort_values().tail(top).index
        fig, ax = plt.subplots(figsize=(WIDTH * 0.6, 0.2 * top + 0.8))
        ax.barh(
            top_names,
            times[top_names],
            color=[COLORS[self.family[m]] for m in top_names],
            height=0.7,
        )
        ax.set_xlabel("minutes per seed over 17 datasets (shared cache)")
        ax.grid(axis="y", visible=False)
        self.save(fig, "measure_cost")

    def scaling(self) -> None:
        pool = self.runs("seed=*/*/pool_timings.csv").sum(axis=0).groupby(level=0).mean()
        measures = self.runs("seed=*/*/timings.csv").sum(axis=0).groupby(level=0).mean()
        sizes = {}
        for name in self.datasets:
            d = load_ucr(name)
            sizes[name] = d.X.shape[0] * d.X.shape[1]
        size = pd.Series(sizes)
        fig, ax = plt.subplots(figsize=(WIDTH * 0.7, 3.0))
        ax.scatter(size[pool.index], pool, color="#4d4d4d", label="pool (8 members)", s=24)
        ax.scatter(
            size[measures.index],
            measures,
            color=COLORS["raw"],
            marker="s",
            label="all measures",
            s=24,
        )
        for name in ("Computers", "SwedishLeaf", "CBF", "Coffee"):
            ax.annotate(
                name,
                (size[name], pool[name]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=6.5,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"dataset size $n\times T$ (points)")
        ax.set_ylabel("seconds per run")
        ax.legend()
        self.save(fig, "scaling")

    def cost_vs_quality(self) -> None:
        """Quality against the cost of each measure computed alone (``python -m study.analysis.timing``)."""
        files = glob.glob(
            str(self.a / "standalone_timing" / "seed=*" / "*" / "timing_standalone.csv")
        )
        if not files:
            return
        alone = pd.concat([pd.read_csv(f, index_col=0).iloc[:, 0] for f in files], axis=1)
        seconds = alone.median(axis=1)
        rho = self.rho["probability"]
        names = [m for m in rho.index if m in seconds.index]
        fig, ax = plt.subplots(figsize=(WIDTH * 0.9, 3.7))
        for family in COLORS:
            chosen = [m for m in names if self.family[m] == family]
            ax.scatter(
                seconds[chosen],
                rho[chosen],
                s=16,
                color=COLORS[family],
                label=AXIS_LABEL[family],
                alpha=0.85,
                edgecolor="white",
                linewidth=0.3,
            )
        labelled = sorted(
            (
                "mTLSC",
                "Consensus_LSC",
                "mTKDN",
                "TKDN",
                "LSC_dtw",
                "kDN_dtw",
                "RidgeLOO",
                "kDN_euclidean",
            ),
            key=lambda m: -rho[m],
        )
        for row, m in enumerate(labelled):
            ax.annotate(
                m,
                (seconds[m], rho[m]),
                xytext=(40, 0.78 - 0.065 * row),
                textcoords="data",
                fontsize=6.5,
                va="center",
                arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "gray"},
            )
        ax.set_xscale("log")
        ax.set_xlim(right=400)
        ax.set_xlabel(
            f"seconds per dataset, measure computed alone (median of {len(files)} datasets)"
        )
        ax.set_ylabel(r"mean $\rho$ (probability reference)")
        ax.legend(loc="lower right")
        self.save(fig, "cost_vs_quality")

    def run(self) -> None:
        for step in (
            self.ranking,
            self.datasets_scatter,
            self.distribution,
            self.adaptation,
            self.pool_ablation,
            self.components,
            self.synthetic,
            self.detection,
            self.pool_cost,
            self.measure_cost,
            self.scaling,
            self.cost_vs_quality,
        ):
            step()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT, help="artifacts root")
    parser.add_argument("--out", type=Path, default=Path("paper/figures"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    args = parser.parse_args(argv)
    datasets = completed(args.artifacts, args.datasets, args.seeds)
    Figures(args.artifacts, args.out, args.seeds, datasets).run()


if __name__ == "__main__":
    main()

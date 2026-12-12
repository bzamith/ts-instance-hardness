"""Writes the tables and numbers of ``paper/main.tex`` from the artifacts of an experiment.

Nothing in the paper's tables or quoted figures is typed by hand: this module reads the correlation
tables, the pool scores and timings, the ablations and the synthetic study, and writes LaTeX
fragments (tabulars and ``\\newcommand`` numbers) under ``paper/generated/``.
"""

from __future__ import annotations

import argparse
import glob
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from study.analysis.report import compare
from study.settings import ROOT, SEEDS
from study.validation.study import factor_table, trends
from tsihm.data import add_dataset_filter, completed, load_ucr

FAMILY_OF_MEMBER = {
    "knn_dtw": "distance",
    "boss": "dictionary",
    "rdst": "shapelet",
    "catch22": "feature",
    "tsf": "interval",
    "rocket": "convolution",
    "fcn": "deep learning",
    "hc2": "hybrid",
}
AXIS_LABEL = {"classic": "classical", "raw": "TS (raw)", "transformed": "TS (transformed)"}
NEIGHBOURHOOD = ("kDN", "N1", "N2", "LSC", "LSR", "Harmfulness", "Usefulness")
TREE = ("DS", "DCP", "TD_P", "TD_U")
LIKELIHOOD = ("CL", "CLD")
OVERLAP = ("F1", "F2", "F3", "F4")
FOCAL_SYNTHETIC = ("mTLSC", "mTKDN", "kDN_dtw", "LSC_dtw", "RidgeLOO")
LEVEL_FACTORS = ("noise", "overlap", "phase_shift", "warping", "length", "n_classes")


def signed(value: float) -> str:
    return "" if pd.isna(value) else f"{value:+.3f}"


def esc(text: object) -> str:
    return re.sub(r"([_&%#$])", r"\\\1", str(text))


def mono(name: str) -> str:
    return r"\texttt{" + esc(name) + "}"


def num(value: float, digits: int = 3) -> str:
    return "--" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def p_value(value: float) -> str:
    if pd.isna(value):
        return "--"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def tabular(header: Sequence[str], rows: Sequence[Sequence[str]], align: str) -> str:
    lines = [
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def longtable(header: Sequence[str], rows: Sequence[Sequence[str]], align: str) -> str:
    head = " & ".join(header) + r" \\"
    lines = [rf"\begin{{longtable}}{{{align}}}", r"\toprule", head, r"\midrule", r"\endfirsthead"]
    lines += [r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\end{longtable}"]
    return "\n".join(lines) + "\n"


class Paper:
    def __init__(self, root: Path, out: Path, seeds: Sequence[int], datasets: Sequence[str]):
        self.root, self.out, self.seeds, self.datasets = root, out, tuple(seeds), tuple(datasets)
        self.a = root
        self.out.mkdir(parents=True, exist_ok=True)
        self.numbers: dict[str, str] = {}
        self.corr = {
            k: pd.read_csv(self.a / f"correlation_{k}.csv", index_col=0)
            for k in ("probability", "error")
        }
        self.cmp = {k: compare(t) for k, t in self.corr.items()}
        self.axis = self.cmp["probability"]["summary"]["family"].to_dict()

    def write(self, name: str, content: str) -> None:
        (self.out / f"{name}.tex").write_text(content)

    def number(self, key: str, value: float, digits: int = 3) -> None:
        self.numbers[key] = num(value, digits)

    def rho(self, kind: str, measure: str) -> float:
        return float(self.cmp[kind]["summary"]["mean_rho"].get(measure, np.nan))

    def best(self, kind: str, names: Sequence[str]) -> tuple[str, float]:
        values = {n: self.rho(kind, n) for n in names if n in self.corr[kind].columns}
        top = max(values, key=lambda n: -np.inf if np.isnan(values[n]) else values[n])
        return top, values[top]

    # --- tables -----------------------------------------------------------------------------

    def datasets_table(self) -> None:
        rows = []
        for name in self.datasets:
            d = load_ucr(name)
            rows.append([mono(name), str(len(d.y)), str(d.X.shape[1]), str(len(np.unique(d.y)))])
        self.write("datasets", longtable(["Dataset", "$n$", "$T$", "Classes"], rows, "lrrr"))

    def pool_table(self) -> None:
        scores = pd.concat(
            [pd.read_csv(f) for f in glob.glob(str(self.a / "seed=*/*/pool_scores.csv"))]
        )
        mean = scores.groupby("model")[["accuracy", "f1", "log_loss", "ece"]].mean()
        seconds = pd.concat(
            [
                pd.read_csv(f, index_col=0).iloc[:, 0].rename(f)
                for f in glob.glob(str(self.a / "seed=*/*/pool_timings.csv"))
            ],
            axis=1,
        ).sum(axis=1)
        runs = len(glob.glob(str(self.a / "seed=*/*/pool_timings.csv")))
        order = mean.sort_values("f1", ascending=False).index
        rows = [
            [
                mono(m),
                FAMILY_OF_MEMBER[m],
                num(mean.loc[m, "accuracy"]),
                num(mean.loc[m, "f1"]),
                num(mean.loc[m, "log_loss"]),
                num(mean.loc[m, "ece"]),
                f"{seconds[m] / runs:.0f}",
            ]
            for m in order
        ]
        self.write(
            "pool",
            tabular(
                ["Member", "Family", "Acc.", "F1", "Log-loss", "ECE", "s / run"],
                rows,
                "llrrrrr",
            ),
        )
        self.number("PoolRuns", runs, 0)
        self.number("PoolBestF", mean["f1"].max())

    def ranking_table(self, top: int = 24) -> None:
        prob, err = self.cmp["probability"]["summary"], self.cmp["error"]["summary"]
        rows = []
        for m in prob.index[:top]:
            rows.append(
                [
                    mono(m),
                    AXIS_LABEL[prob.loc[m, "family"]],
                    num(prob.loc[m, "mean_rho"]),
                    num(prob.loc[m, "sd"]),
                    num(prob.loc[m, "worst"]),
                    num(err["mean_rho"].get(m)),
                ]
            )
        self.write(
            "ranking",
            tabular(
                ["Measure", "Kind", r"$\bar\rho$", "sd", "worst", r"$\bar\rho_{\mathrm{err}}$"],
                rows,
                "llrrrr",
            ),
        )

    def versus_table(self, top: int = 12) -> None:
        prob, err = self.cmp["probability"]["vs_classic"], self.cmp["error"]["vs_classic"]
        rows = []
        for m in prob.index[:top]:
            r, e = prob.loc[m], err.loc[m] if m in err.index else None
            rows.append(
                [
                    mono(m),
                    f"{r['mean_diff']:+.3f}",
                    f"{int(r['wins'])}/{int(r['losses'])}",
                    p_value(r["p_holm"]),
                    f"{e['mean_diff']:+.3f}" if e is not None else "--",
                    p_value(e["p_holm"]) if e is not None else "--",
                ]
            )
        self.write(
            "versus",
            tabular(
                [
                    "Measure",
                    r"$\Delta\rho$",
                    "W/L",
                    r"$p_{\mathrm{Holm}}$",
                    r"$\Delta\rho_{\mathrm{err}}$",
                    r"$p_{\mathrm{Holm,err}}$",
                ],
                rows,
                "lrrrrr",
            ),
        )
        for key, m in (
            ("Mtlsc", "mTLSC"),
            ("ConsLsc", "Consensus_LSC"),
            ("Mtkdn", "mTKDN"),
            ("Tkdn", "TKDN"),
        ):
            self.number(f"{key}Prob", self.rho("probability", m))
            self.number(f"{key}Gap", prob.loc[m, "mean_diff"])
            self.number(f"{key}P", prob.loc[m, "p_holm"])
            self.number(f"{key}Err", self.rho("error", m))
        self.number("MtlscWins", prob.loc["mTLSC", "wins"], 0)
        self.number("MtlscLosses", prob.loc["mTLSC", "losses"], 0)
        self.number("ConsLscWins", prob.loc["Consensus_LSC", "wins"], 0)
        self.number("ConsLscLosses", prob.loc["Consensus_LSC", "losses"], 0)
        classic = [c for c in self.corr["probability"] if self.axis.get(c) == "classic"]
        name, value = self.best("probability", classic)
        self.numbers["BestClassicName"] = mono(name)
        self.number("BestClassicProb", value)
        name, value = self.best("error", classic)
        self.numbers["BestClassicNameErr"] = mono(name)
        self.number("BestClassicErr", value)
        top_err = self.cmp["error"]["summary"].index[0]
        self.numbers["TopErrName"] = mono(top_err)
        self.number("TopErr", self.rho("error", top_err))
        self.number("ErrPmin", err["p_holm"].min())

    def adaptation_table(self) -> None:
        """Each classical measure with its Euclidean and DTW version, or its best temporal version."""

        def pair(name: str) -> list[str]:
            return [num(self.rho(kind, name)) for kind in ("probability", "error")]

        rows = []
        for m in NEIGHBOURHOOD:
            rows.append([mono(m), *pair(f"{m}_euclidean"), *pair(f"{m}_dtw"), "--", "--", "--"])
        for m in (*TREE, *LIKELIHOOD, *OVERLAP):
            candidates = [c for c in self.corr["probability"] if c.startswith(m + "_")]
            name, _ = self.best("probability", candidates)
            rows.append([mono(m), *pair(m), "--", "--", mono(name), *pair(name)])
        header = [
            "Classical",
            r"flat $\rho$",
            r"$\rho_{\mathrm{err}}$",
            r"DTW $\rho$",
            r"$\rho_{\mathrm{err}}$",
            "Best temporal version",
            r"$\rho$",
            r"$\rho_{\mathrm{err}}$",
        ]
        self.write("adaptation", tabular(header, rows, "lrrrrlrr"))

    def ablation_tables(self) -> None:
        agree = pd.read_csv(self.a / "ablation_reference_agreement.csv", index_col=0)
        summary = {
            k: pd.read_csv(self.a / f"ablation_summary_{k}.csv", index_col=0)
            for k in ("probability", "error")
        }
        members = [m for m in summary["probability"].index if m.count("-") == 1]
        closest = "-knn_dtw-rocket"
        pairs = [i for i in summary["probability"].index if i.count("-") == 2 and i != closest]
        rows = []

        def line(label: str, frame_p: pd.Series, frame_e: pd.Series, agreement: float) -> list[str]:
            return [
                label,
                num(agreement),
                num(frame_p["mTLSC"]),
                num(frame_p["best_classic"]),
                f"{frame_p['gap_mTLSC']:+.3f}",
                p_value(frame_p["p_holm_mTLSC"]),
                num(frame_e["mTLSC"]),
                num(frame_e["best_classic"]),
                f"{frame_e['gap_mTLSC']:+.3f}",
            ]

        for label in ["full", *members, closest]:
            nice = (
                "full pool" if label == "full" else "$-$ " + mono(label[1:].replace("-", " $-$ "))
            )
            nice = nice.replace(
                r"\texttt{knn\_dtw $-$ rocket}", r"\texttt{knn\_dtw} $-$ \texttt{rocket}"
            )
            rows.append(
                line(
                    nice,
                    summary["probability"].loc[label],
                    summary["error"].loc[label],
                    float(agree.loc[label, "probability"]),
                )
            )
        control_p = (
            summary["probability"]
            .loc[pairs, ["mTLSC", "best_classic", "gap_mTLSC", "p_holm_mTLSC"]]
            .astype(float)
            .mean()
        )
        control_e = (
            summary["error"].loc[pairs, ["mTLSC", "best_classic", "gap_mTLSC"]].astype(float).mean()
        )
        control_p["p_holm_mTLSC"] = np.nan
        rows.append(
            line(
                "mean of other pairs",
                control_p,
                control_e,
                float(agree.loc[pairs, "probability"].mean()),
            )
        )
        self.write(
            "pool_ablation",
            tabular(
                [
                    "Left out",
                    r"agree",
                    r"mTLSC",
                    r"best cl.",
                    r"$\Delta$",
                    r"$p_{\mathrm{H}}$",
                    r"mTLSC",
                    r"best cl.",
                    r"$\Delta$",
                ],
                rows,
                "lrrrrrrrr",
            ),
        )
        sp, se = summary["probability"], summary["error"]
        self.number("AblNoKnnMtlsc", sp.loc["-knn_dtw", "mTLSC"])
        self.number("AblNoKnnClassic", sp.loc["-knn_dtw", "best_classic"])
        self.number("AblNoKnnGap", sp.loc["-knn_dtw", "gap_mTLSC"])
        self.number("AblNoRocketMtlsc", sp.loc["-rocket", "mTLSC"])
        self.number("AblNoTsfP", sp.loc["-tsf", "p_holm_mTLSC"])
        self.number("AblNoTsfGap", sp.loc["-tsf", "gap_mTLSC"])
        self.number("AblErrKdnFull", se.loc["full", "best_classic"])
        self.number("AblErrKdnNoKnn", se.loc["-knn_dtw", "best_classic"])
        self.number("AblErrMtlscFull", se.loc["full", "mTLSC"])
        self.number("AblErrMtlscNoKnn", se.loc["-knn_dtw", "mTLSC"])
        self.number("AblErrGapNoKnn", se.loc["-knn_dtw", "gap_mTLSC"])
        self.number("AblErrPNoKnn", se.loc["-knn_dtw", "p_holm_mTLSC"])
        body = agree.drop(index=[i for i in agree.index if i.count("-") > 1 or i == "full"])
        self.number("AgreeMin", float(body.min().min()), 2)
        self.number("AgreeMax", float(body.max().max()), 3)
        self.number("AgreeFcn", float(agree.loc["-fcn", "probability"]), 2)

    def components_table(self) -> None:
        prob = pd.read_csv(self.a / "ablation_components_probability.csv", index_col=0)
        err = pd.read_csv(self.a / "ablation_components_error.csv", index_col=0)
        rows = []
        for variant in prob.index:
            r, e = prob.loc[variant], err.loc[variant]
            rows.append(
                [
                    esc(variant) if variant != "full" else r"\textbf{full mTLSC}",
                    num(r["mean_rho"]),
                    signed(r["mean_diff"]) or "--",
                    "--" if pd.isna(r["wins"]) else f"{int(r['wins'])}/{int(r['losses'])}",
                    p_value(r["p_holm"]),
                    num(e["mean_rho"]),
                    signed(e["mean_diff"]) or "--",
                    p_value(e["p_holm"]),
                ]
            )
        self.write(
            "components",
            tabular(
                [
                    "Variant",
                    r"$\bar\rho$",
                    r"$\Delta$",
                    "W/L",
                    r"$p_{\mathrm{H}}$",
                    r"$\bar\rho_{\mathrm{err}}$",
                    r"$\Delta_{\mathrm{err}}$",
                    r"$p_{\mathrm{H,err}}$",
                ],
                rows,
                "lrrrrrrr",
            ),
        )
        for key, variant in (
            ("AlphaZero", "mean only (alpha 0)"),
            ("AlphaOne", "peak only (alpha 1)"),
            ("LongScales", "long scales"),
            ("NTwo", "N2 instead of LSC"),
        ):
            self.number(f"Comp{key}", prob.loc[variant, "mean_rho"])
            self.number(f"Comp{key}Diff", prob.loc[variant, "mean_diff"])
            self.number(f"Comp{key}P", prob.loc[variant, "p_holm"])
        single = prob.loc[[v for v in prob.index if v.startswith("scale ")], "mean_rho"]
        self.number("CompSingleMin", single.min())
        self.number("CompSingleMax", single.max())

    def synthetic_tables(self) -> None:
        root = self.root / "synthetic"
        study = pd.read_csv(root / "factor_study.csv")
        self.number("SynSeeds", study["seed"].nunique(), 0)
        self.number("SynConditions", study["condition"].nunique(), 0)
        mean = {
            k: study[study["reference"] == k].groupby("measure")["rho"].mean().fillna(0.0)
            for k in ("probability", "error")
        }
        top = mean["probability"].sort_values(ascending=False).index[:10]
        extra = [
            m
            for m in ("kDN_dtw", "LSC_dtw", "N2_dtw", "kDN_euclidean", "DS_catch22", "CLD_catch22")
            if m not in top
        ]
        rows = [
            [mono(m), num(mean["probability"][m]), num(mean["error"][m])] for m in [*top, *extra]
        ]
        self.write(
            "synthetic_top",
            tabular(["Measure", r"$\bar\rho$", r"$\bar\rho_{\mathrm{err}}$"], rows, "lrr"),
        )
        self.number("SynTopProb", mean["probability"].max(), 2)
        self.numbers["SynTopName"] = mono(mean["probability"].idxmax())
        for key, m in (("Mtlsc", "mTLSC"), ("KdnDtw", "kDN_dtw"), ("LscDtw", "LSC_dtw")):
            self.number(f"Syn{key}", mean["probability"][m], 2)
        table = trends(study, "probability")
        parts = []
        for factor in LEVEL_FACTORS:
            block = factor_table(table, factor).drop(columns="trend").loc[list(FOCAL_SYNTHETIC)]
            for level in block.columns:
                parts.append(
                    [esc(factor), esc(level), *[num(block.loc[m, level], 2) for m in block.index]]
                )
        self.write(
            "synthetic_levels",
            longtable(["Factor", "Level", *[mono(m) for m in FOCAL_SYNTHETIC]], parts, "llrrrrrr"),
        )
        detection = pd.read_csv(root / "conflict_detection.csv", index_col=0)
        rows = [[mono(m), *[num(v, 2) for v in detection.loc[m]]] for m in detection.index]
        self.write(
            "detection",
            tabular(["Measure", *[f"{c}" for c in detection.columns]], rows, "lrrrr"),
        )
        for key, m in (
            ("Mtlsc", "mTLSC"),
            ("Mtkdn", "mTKDN"),
            ("KdnDtw", "kDN_dtw"),
            ("LscDtw", "LSC_dtw"),
        ):
            self.number(f"Auc{key}Lo", detection.loc[m].min(), 2)
            self.number(f"Auc{key}Hi", detection.loc[m].max(), 2)

    def time_table(self) -> None:
        """Minutes per seed over all datasets, summed from the per-run timing files."""
        runs = lambda pattern: [  # noqa: E731
            pd.read_csv(f, index_col=0).iloc[:, 0] for f in glob.glob(str(self.a / pattern))
        ]
        measures = (
            pd.concat(runs("seed=*/*/timings.csv"), axis=1).sum(axis=1) / len(self.seeds) / 60
        )
        pool = (
            pd.concat(runs("seed=*/*/pool_timings.csv"), axis=1).sum(axis=1) / len(self.seeds) / 60
        )
        top = measures.sort_values(ascending=False).head(10)
        rows = [[mono(m), f"{v:.1f}"] for m, v in top.items()]
        self.write("times", tabular(["Measure", "min / seed"], rows, "lr"))
        self.number("PoolMinPerSeed", pool.sum(), 0)
        self.number("MeasuresMinPerSeed", measures.sum(), 0)
        self.number("BossShare", pool["boss"] / pool.sum() * 100, 0)
        files = glob.glob(
            str(self.a / "standalone_timing" / "seed=*" / "*" / "timing_standalone.csv")
        )
        if files:
            alone = pd.concat([pd.read_csv(f, index_col=0).iloc[:, 0] for f in files], axis=1)
            median = alone.median(axis=1)
            self.number("AloneDatasets", len(files), 0)
            for key, name in (
                ("Mtlsc", "mTLSC"),
                ("Mtkdn", "mTKDN"),
                ("Tkdn", "TKDN"),
                ("LscDtw", "LSC_dtw"),
                ("KdnDtw", "kDN_dtw"),
                ("Ridge", "RidgeLOO"),
                ("ConsLsc", "Consensus_LSC"),
                ("Dds", "DDS"),
            ):
                self.number(f"Alone{key}", median[name], 1)

    def full_table(self) -> None:
        prob, err = self.cmp["probability"]["summary"], self.cmp["error"]["summary"]
        rows = [
            [
                mono(m),
                AXIS_LABEL[prob.loc[m, "family"]],
                num(prob.loc[m, "mean_rho"]),
                num(prob.loc[m, "sd"]),
                num(err["mean_rho"].get(m)),
            ]
            for m in prob.index
        ]
        self.write(
            "full_ranking",
            longtable(
                ["Measure", "Kind", r"$\bar\rho$", "sd", r"$\bar\rho_{\mathrm{err}}$"],
                rows,
                "llrrr",
            ),
        )
        self.number("NMeasures", len(prob), 0)
        self.number("NDatasets", len(self.corr["probability"]), 0)
        self.number("NDatasetsLess", len(self.corr["probability"]) - 1, 0)
        self.number("NSeeds", len(self.seeds), 0)

    def trees_numbers(self) -> None:
        flat = self.best("probability", TREE)
        temporal = self.best(
            "probability",
            [
                c
                for c in self.corr["probability"]
                if c.split("_")[0] in ("DS", "DCP", "TD") and c not in TREE
            ],
        )
        self.numbers["TreeFlatName"], self.numbers["TreeTempName"] = (
            mono(flat[0]),
            mono(temporal[0]),
        )
        self.number("TreeFlat", flat[1])
        self.number("TreeTemp", temporal[1])
        like = self.best(
            "probability", [c for c in self.corr["probability"] if c.startswith(("CL_", "CLD_"))]
        )
        self.numbers["LikeTempName"] = mono(like[0])
        self.number("LikeTemp", like[1])
        self.number("LikeFlat", self.rho("probability", "CLD"))
        self.number(
            "OverlapBestTemp",
            self.best(
                "probability", [c for c in self.corr["probability"] if re.match(r"F[1-4]_", c)]
            )[1],
        )

    def run(self) -> None:
        self.datasets_table()
        self.pool_table()
        self.versus_table()
        self.ranking_table()
        self.adaptation_table()
        self.ablation_tables()
        self.components_table()
        self.synthetic_tables()
        self.time_table()
        self.full_table()
        self.trees_numbers()
        self.write(
            "numbers",
            "".join(f"\\newcommand{{\\num{k}}}{{{v}}}\n" for k, v in sorted(self.numbers.items())),
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts", type=Path, nargs="?", default=ROOT, help="artifacts root")
    parser.add_argument("--out", type=Path, default=Path("paper/generated"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    add_dataset_filter(parser)
    args = parser.parse_args(argv)
    datasets = completed(args.artifacts, args.datasets, args.seeds)
    Paper(args.artifacts, args.out, args.seeds, datasets).run()


if __name__ == "__main__":
    main()

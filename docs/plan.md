# Plan for the journal version

`scripts/reproduce.sh` is the single entry point. The study has **one main run** (the protocol on all the
datasets) and **eight experiments** that read what the main run produced (or, for the synthetic and
label-noise ones, generate their own data). Every stage resumes from what is on disk, and nothing that
goes into the paper is produced by hand.

```
artifacts/
  datasets.csv, datasets.txt     inventory
  seed=<s>/<dataset>/            the main run: one folder per dataset and seed
  correlation_*.csv, skipped.csv summaries of the main run
  report.txt                     main results
  ablation_*.csv                 experiment A
  synthetic/                     experiments B and C (never pooled with the real data)
  standalone_timing/             experiment D
  rank_metrics_*.csv, statistics/, sensitivity/, meta/, combination/, embedding/,
  label_noise/, utility/         experiments E to L
paper/                           main.tex, plus tables, numbers and figures generated from artifacts/
```

## 1. Order of execution

```bash
scripts/reproduce.sh inventory      # 0. sizes of the datasets; read datasets.txt before the next line
scripts/reproduce.sh experiment     # 1. THE MAIN RUN (longest stage; days)
scripts/reproduce.sh report         # 2. main results
scripts/reproduce.sh ablation timing synthetic localisation        # 3. experiments A to D
scripts/reproduce.sh rank_metrics statistics sensitivity meta combination embedding   # 4. E to J
scripts/reproduce.sh label_noise utility                           # 5. K and L
scripts/reproduce.sh paper          # 6. tables, figures, main.pdf
```

`scripts/reproduce.sh` with no argument runs all of it; `--list` prints the stages. Settings: `SEEDS`
(default `0 13 42 121 1050`), `ARTIFACTS`, `MAX_COST` (the cost criterion `n² · T`, default none; the study uses `5e9`), `FAST=1`
(smoke run), `STRICT=1` (stop at a stage not implemented yet).

## 2. The main run (`experiment`)

**Datasets.** One fixed list, `tsihm.data.DATASETS`: the 85 datasets of Bagnall et al. (2017) plus
Chinatown, 86 univariate equal-length datasets. **Inclusion criterion: `n² · T ≤ 5·10⁹`** (`n` series
of length `T`), the quantity the cost of the distance matrices grows with. It keeps 73 of the 86 and
leaves out 13 (listed with their value in `scripts/distribution/excluded.csv`, from the largest
down: StarLightCurves, ElectricDevices, UWaveGestureLibraryAll, FordA, the two
NonInvasiveFetalECGThorax, FordB, Wafer, the three UWaveGestureLibrary axes, Mallat and HandOutlines).
The limit was set by the computational budget of the study, and the paper says so. Also skipped, and
listed with the reason in `skipped.csv`: missing values, a class with fewer series than folds, or a
failure while running (the run goes on with the next dataset). The cap is `--max-cost 5e9` of
`study.experiment` (`MAX_COST` in `scripts/reproduce.sh` and `scripts/run_parallel.sh`).

**Protocol, per dataset and seed.**

1. *Pool.* Eight calibrated members (`CalibratedClassifierCV`, sigmoid, cv=3), one per family of the
   TSC taxonomy, 5-fold stratified folds shared by all members. Out-of-fold probabilities are stored
   member by member, each signed with its settings, so changing the pool reruns only what changed.
2. *References.* `probability` = 1 − mean out-of-fold probability of the true class; `error` = share
   of members that misclassify the series.
3. *Measures.* 121 columns: classical measures with Euclidean and DTW, TS-IHM, the proposals
   (`mTKDN`, `mTLSC`, `mTN2` × DTW, MSM, ERP, SBD windows), temporal trees, and feature-space CL/CLD/F1–F4.
4. *Correlation.* Spearman of each measure against each reference.

**Seed sharing.** 71 of the 121 columns do not depend on the seed. On real datasets they are computed
once and lent to the other seeds (about 2.3× the cost of one seed instead of 5×). Synthetic data never
borrows.

**Outputs.** `seed=<s>/<dataset>/` (measures, out-of-fold probabilities, timings),
`correlation_*.csv` (rebuilt from every finished dataset, so a partial rerun never shrinks them),
`skipped.csv`.

**Cost.** On the 17 datasets run so far, per seed: pool 8.3 h, measures 1.3 h. The others depend on
size; the SBD windows are the slowest measures. The 17 earlier datasets are reused; only the 10 new
columns are computed for them.

**`report`** (minutes). Average of the per-dataset Spearman over seeds; ranking; Friedman with
Nemenyi (descriptive); paired Wilcoxon with Holm against the strongest classical measure, chosen
leave-one-out. Writes `report.txt`. Answers: *does any cheap measure beat the best classical one, on
each reference?*

## 3. The experiments

Nothing in the focused analyses is fixed beforehand: "best proposed measure" and "strongest classical
measure" are read from the correlation tables of the main run (`study.analysis.focus`). Choosing them on the
same datasets they are described on flatters them, so these analyses are descriptive; the inference stays
in `report` and `statistics`, which test every challenger against a classical measure chosen
leave-one-out.

All twelve are implemented and tested. A module of `study.analysis` only reads artifacts, never trains
the pool, and takes `artifacts/` as argument. The ones that recompute something (`sensitivity`,
`label_noise`, `utility`) keep what they compute per dataset and resume, and leave out datasets above a
size cap of their own (`--max-instances`: 1000 series, 500 for `label_noise`, whose measures run once
per noise rate), listing them in the output.

| | Stage | Module | Question | Needs | Cost | Status |
|---|---|---|---|---|---|---|
| A | `ablation` | `study.analysis.ablation {pool,components}` | Is the result an artefact of the pool? Which part of mTLSC (the window measure the study started from) matters? | main run | minutes | implemented |
| B | `synthetic` | `study.validation factors` | Which data conditions (noise, overlap, imbalance, length…) make each measure work? 23 conditions | nothing | hours | implemented |
| C | `localisation` | `study.validation localisation` | Do the measures find planted conflicts (AUC)? | nothing | hours | implemented |
| D | `timing` | `study.analysis.timing` | What does each measure cost alone? Five small datasets, seed 0 | nothing | ~1 h | implemented |
| E | `rank_metrics` | `study.analysis.rank_metrics` | Do the conclusions hold at the top of the ranking? Kendall τ, precision@k (5%, 10% hardest), NDCG, same tests as `report` | main run | minutes | implemented |
| F | `statistics` | `study.analysis.statistics` | How certain are the differences? Critical-difference diagram, bootstrap CI over datasets of mean ρ and of the gain over the best classical, variance components (dataset, seed, residual) | main run | minutes | implemented |
| G | `sensitivity` | `study.analysis.sensitivity` | Is the best window measure a lucky setting? Scales, α, stride and the distance inside the windows: one factor at a time plus a scales × α factorial; window profiles shared between grid points. The family (mTKDN, mTLSC or mTN2) is the best one of the main run unless `--family` says otherwise | datasets | hours | implemented |
| H | `meta` | `study.analysis.meta` | For which data does the gain appear? Gain of the best proposed measure over the strongest classical one (both read from the main run, not fixed in advance) against n, length, classes, imbalance, pool accuracy; leave-one-dataset-out regression | main run | minutes | implemented |
| I | `combination` | `study.analysis.combination` | Are the families complementary? Correlation map, clustering, rank averages, greedy selection and stacking with leave-one-dataset-out | main run | minutes | implemented |
| J | `embedding` | `study.analysis.embedding` | Does a 2-D map of the measures separate hard from easy series (PyHard/ISA style)? | main run | minutes | implemented |
| K | `label_noise` | `study.validation.label_noise` | Ground truth independent of the pool: labels flipped (5, 10, 20%) at known positions; AUC and precision@k of each measure, against the pool's own hardness as a baseline; wrong label or hard boundary (AUC restricted to series that were already hard)? | datasets | hours (measures per noise rate, no pool) | implemented |
| L | `utility` | `study.validation.utility` | Do the measures serve a purpose? Prune the hardest 5, 10 and 20% of the training set (clean, and with 10% of the training labels flipped) and measure test accuracy of kNN-DTW, ROCKET and TSF, against random pruning and pruning by a pool run on the training set alone. Selectors: the best proposed and the strongest classical measure of the main run. Hardness of test series is not asked: the measures score only the series they are given, with their labels | datasets | hours (final models, not the pool) | implemented |

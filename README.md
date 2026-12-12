# Instance Hardness for Time Series Classification

Which instances of a time series classification (TSC) dataset are hard, and can a cheap, model-free measure find them? The experiment follows Torquette et al. (2024) and the protocol of [`mtr-instance-hardness`](../mtr-instance-hardness): a pool of classifiers defines hardness empirically, and each cheap measure is scored by how well it recovers that ranking (Spearman).

Two families of measures are compared:

- **Classical** measures (kDN, N1, N2, LSC, LSR, Harmfulness, Usefulness, DS, DCP, TD_P, TD_U, CL, CLD, MV, CB, F1-F4), ported from `PhDExperiments`. The seven neighbourhood measures run with the Euclidean distance **and** with DTW (`kDN_euclidean`, `kDN_dtw`, ...); the others do not read a distance and run once.
- **TS-IHM**, ten measures made for time series, in two axes.

| Axis | Column | Measure | Idea |
|---|---|---|---|
| Raw | `TKDN` | temporal kDN profile `h_x(t)` | kDN on sliding DTW windows: *where* the series is confused |
| Raw | `DDS` | distance disagreement | do Euclidean, DTW, MSM and ERP pick the same nearest unlike neighbour? |
| Raw | `DE_intra` | intraclass elasticity | share of the distance to its class explained by time warping |
| Raw | `IH_hub` | bad hubness | how often the series is a neighbour of other classes |
| Raw | `IH_feat` | kDN on catch22 descriptors | hardness in a global-statistics space |
| Transformed | `TFO` | time-frequency overlap | cosine of STFT spectrograms against a class mean |
| Transformed | `SMC` | shapelet conflict | closest same-class vs other-class shapelet |
| Transformed | `ORS` | fragility under linear simplification | smallest RDP tolerance that flips a classifier |
| Transformed | `IOS_AE` | class autoencoder reconstruction error | atypicality in a latent space |
| Transformed | `LOF_MP` | LOF of the matrix profile | unusual pattern of discords |

Six more measures were added to track the pool's errors more closely (`proposed_measures()`): `mTKDN` (TKDN over several window sizes), `wDNE` and `wDNE_own` (distance-weighted neighbourhood entropy, and the same weights applied to the instance's own class), `kDN_ROCKET` and `Hybrid_N2` (neighbourhoods in the MiniRocket space), and `PSI` (stability of an anchor classifier under jitter and time warping).

The tree measures (`DS`, `DCP`, `TD_P`, `TD_U`) are also computed on temporal representations instead of the raw points: `DS_shapelet`, `TD_P_interval`, `DCP_catch22`, `DS_minirocket`, and so on. These are CART trees on shapelet distances, TSF-style interval features, catch22 or MiniRocket, since no library ships a single shapelet tree.

Likewise `CL`/`CLD` (calibrated naive Bayes) and `F1`-`F4` (class overlap) are computed on catch22, interval, Fourier-magnitude and window features (`CL_catch22`, `F2_fourier`, ...), plus MiniRocket for `CL`/`CLD` only: with hundreds of correlated kernels nearly every feature overlaps, so `F1`-`F4` would say little there. Like their flat versions they are in-sample.

**Scope.** The study is transductive: it asks how hard each series is inside a dataset that is already known, not how hard a future series will be. So MiniRocket, the standardisation and the neighbourhoods are fitted without labels on every series that is then scored, and the in-sample measures above are fitted on them too. `study.analysis.in_sample` repeats the comparison without those measures. The pool is also not eight independent voices: HC2 contains shapelet, interval, convolution and dictionary modules, so the pool ablation (`study.analysis.ablation pool`) is the way to read the reference.

All scores grow with hardness. Comparisons of an instance with the rest of the dataset are leave-one-out; the model-dependent measures (`ORS`, `IOS_AE`) are cross-fitted.

## Layout

The repository has two parts. `src/tsihm/` is the library: it installs, and nothing in it knows about the
study. `study/` reproduces the paper with that library and is run from the repository root.

| Path | Contents |
|---|---|
| `src/tsihm/data/` | UCR loading (aeon), the fixed list of the study's datasets, inventory |
| `src/tsihm/distances.py` | Euclidean/DTW/MSM/ERP matrices and neighbourhoods, cached |
| `src/tsihm/pool/` | Pool of eight TSC classifiers (one per family), out-of-fold probabilities, resumable member by member |
| `src/tsihm/reference/` | Model-based hardness references built from the pool |
| `src/tsihm/measures/classic/` | The 19 classical measures, as published (neighbourhood ones with Euclidean and DTW) |
| `src/tsihm/measures/temporal/` | Time-series measures, one package per family: `neighborhood/`, `tree/`, `feature/`, `model/`, `outlier/` |
| `src/tsihm/measures/pipeline.py` | `HardnessEvaluator`: all measures on a dataset, timed |
| `src/tsihm/evaluation/` | Spearman, Friedman/Nemenyi, Wilcoxon + Holm |
| `study/experiment.py` | The main run: the protocol on every dataset and seed, and its command line |
| `study/analysis/` | Analyses that read the artifacts: `report`, `rank_metrics`, `statistics`, `sensitivity`, `meta`, `combination`, `embedding`, `timing`, `ablation/{pool,components}`; `focus` picks the best measures from the results |
| `study/validation/` | Experiments with their own ground truth: synthetic factors, localisation, `label_noise`, and `utility` (pruning the hardest training series) |
| `study/paper/` | Tables, numbers and figures of `paper/main.tex`, generated from the artifacts |
| `study/settings.py`, `study/progress.py` | Where the artifacts live and the seeds; the progress bar of the long stages |
| `scripts/reproduce.sh` | Every stage of the study, from the datasets to the paper |
| `docs/plan.md` | The main run and each experiment: what it asks, what it needs, what it costs |
| `tests/` | `tests/study/` for the study; the rest for the library (`classic/`, `temporal/`, `pool/`, ...) |

Each TS-IHM module exposes the per-instance function (`temporal_kdn_profile(x, X_train, y_train, ...)`, ...) and a `BaseTSMeasure` class that scores a whole dataset leave-one-out.

## Installation

Python 3.11 or 3.12 and Poetry:

```bash
poetry config virtualenvs.in-project true
poetry install
```

## Running everything

Every analysis is a stage of `scripts/reproduce.sh`, and every stage resumes from what is on disk:

```bash
scripts/reproduce.sh                    # all stages, five seeds
scripts/reproduce.sh ablation paper     # only these stages
scripts/reproduce.sh --list             # the stages and what each writes
SEEDS="0" scripts/reproduce.sh          # one seed
MAX_COST=5e9 scripts/reproduce.sh experiment   # skip datasets with n^2 * length above 5e9 (the study's criterion)
FAST=1 scripts/reproduce.sh experiment  # three-member pool, for a smoke run
```

The datasets are fixed in `tsihm.data.DATASETS`: the 85 of the benchmark of Bagnall et al. (2017), the standard set of the field, plus Chinatown (86). Everything is written to `artifacts/`:

| Stage | Module | Output |
|---|---|---|
| `inventory` | `tsihm.data` | `datasets.csv`: size of every dataset of the study |
| `experiment` | `study.experiment` | `seed=<s>/<dataset>/`, `correlation_<reference>.csv`, `skipped.csv` |
| `report` | `study.analysis.report` | `report.txt` |
| `synthetic` | `study.validation factors` | `synthetic/` (a separate experiment) |
| `localisation` | `study.validation localisation` | `synthetic/` |
| `ablation` | `study.analysis.ablation {pool,components}` | `ablation_*.csv` |
| `timing` | `study.analysis.timing` | `standalone_timing/` |
| `paper` | `study.paper` | `paper/generated/*.tex`, `paper/figures/*.pdf`, `paper/main.pdf` |

The stages of `docs/plan.md` that are not written yet (`rank_metrics`, `statistics`, `sensitivity`, `meta`, `combination`, `embedding`, `label_noise`, `utility`) are already in the script: they print that they are planned and are skipped (`STRICT=1` stops instead), and run as soon as their module exists.

Datasets with missing values, a class smaller than the number of folds, `n² · length` above `MAX_COST`, or that fail (for instance out of memory) are skipped, listed in `skipped.csv` with the reason, and the run goes on with the next one. The synthetic data are a **separate experiment**: each of the 23 controlled conditions goes through the same steps as a real dataset, with its own artifacts under `artifacts/synthetic/`, and conditions are interventions, not datasets, so they never enter the tests over the real ones. The synthetic factors are noise, class overlap, phase shift, time warping, series length and number of classes, moved one at a time from a base condition. The localisation check plants a conflict in a known region of some series and asks whether the temporal profile peaks there.

## Running

```bash
poetry run python -m study.experiment --fast --datasets Coffee --seeds 0 --out /tmp/smoke   # smoke run
poetry run python -m study.experiment                                      # all datasets, 5 seeds -> artifacts
```

The pool has one member per family of the taxonomy of Middlehurst et al. (2024): `knn_dtw` (distance), `boss` (dictionary), `rdst` (shapelet), `catch22` (feature), `tsf` (interval), `rocket` (convolution), `fcn` (deep learning, a small PyTorch FCN, since aeon's deep classifiers need TensorFlow) and `hc2` (hybrid, HIVE-COTE 2 with far fewer shapelets, trees, kernels and parameter samples than its defaults, to stay affordable). All are calibrated. Out-of-fold probabilities are stored member by member, each signed with its settings: adding a member runs that member alone, on the folds of the stored ones, and the references and correlations are then rebuilt from the larger pool.

Train and test splits are merged. Per dataset and seed, artifacts go to `artifacts/seed=<seed>/<dataset>/` (`oof_probabilities.npz`, `pool_scores.csv`, `references.csv`, `measures.csv`, `timings.csv`) and an interrupted run resumes from them. Correlations are averaged over seeds per dataset (`artifacts/correlation_<reference>.csv`).

Then compare the measures over all datasets:

```bash
poetry run python -m study.analysis.report artifacts
```

For each reference it prints the ranking (mean rho, worst dataset, wins), the Friedman ranks with the Nemenyi critical difference (descriptive), and the main test: each TS-IHM measure against the strongest classical measure, chosen leave-one-out, by a paired Wilcoxon over datasets with Holm correction.

Two references are computed, `probability` (Eq. 2 of Torquette et al.: one minus the mean out-of-fold probability of the true class, primary) and `error` (share of members that misclassify). A conclusion that holds for only one is fragile.

```python
from tsihm.measures import HardnessEvaluator, default_measures

table = HardnessEvaluator(default_measures(random_state=0)).compute(X, y)  # X: (n, T), y: ints
```

## Deviations from the specification

Four formulas of the specification were adapted so that they measure what their description says. They are documented in each module's docstring.

- **DDS.** `I(y(NUN_d(x)) != y(x))` is identically 1, since a nearest unlike neighbour is of another class by definition. The score is built from the *identity* of the NUN across metrics: `(|D| - max_j m_j) / (|D| - 1)`.
- **SMC.** `d_opp / (d_same + d_opp)` decreases with hardness; the complement `d_same / (d_same + d_opp)` is scored so every measure has the same direction.
- **TFO.** The formula compares with the class mean, the description with the opposing classes. `against="own"` (default) follows the formula; `against="other"` scores the overlap with the opposing classes.

- **wDNE.** The entropy of the neighbour classes does not read the label of the instance, so a series surrounded only by another class scores 0. `wDNE_own` (`1 - P(y(x) | x)`) is reported next to it.
- **PSI.** It measures instability, not error: a stably misclassified series has low PSI.

## Development

```bash
poetry run pytest
poetry run ruff check src tests
```

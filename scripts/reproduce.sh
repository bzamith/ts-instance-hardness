#!/usr/bin/env bash
# Reproduces the study, one stage at a time.
#
#   scripts/reproduce.sh                    every stage, in order
#   scripts/reproduce.sh ablation paper     only these stages
#   scripts/reproduce.sh --list             the stages and what each writes
#
# Every stage resumes from what is on disk, so an interrupted run is continued by running the
# script again. To redo a dataset, delete its folder. Settings (environment variables):
#
#   SEEDS="0 13 42 121 1050"   seeds of the protocol
#   ARTIFACTS=artifacts        root of everything the stages write
#   MAX_COST=5e9               skip datasets whose n^2 * length is larger (default: none; the DTW matrices
#                              grow with it). MAX_INSTANCES=2000 caps the number of series instead.
#   JOBS=1                     cores used by the pool members (-1: all; the results do not change)
#   FAST=1                     three-member pool, for a smoke run
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."  # the paths below are relative to the repository root

SEEDS="${SEEDS:-0 13 42 121 1050}"
ARTIFACTS="${ARTIFACTS:-artifacts}"
JOBS="${JOBS:-1}"
SYNTHETIC="$ARTIFACTS/synthetic"
CAP_FLAG=()
if [[ -n "${MAX_INSTANCES:-}" && "$MAX_INSTANCES" != "0" ]]; then CAP_FLAG+=(--max-instances "$MAX_INSTANCES"); fi
if [[ -n "${MAX_COST:-}" && "$MAX_COST" != "0" ]]; then CAP_FLAG+=(--max-cost "$MAX_COST"); fi
FAST_FLAG=()
if [[ "${FAST:-0}" == "1" ]]; then FAST_FLAG=(--fast); fi

describe() {
  cat <<'LIST'
inventory     size of every dataset of the study            -> datasets.csv
experiment    pool, references, measures, correlations      -> seed=<s>/<dataset>/, correlation_*.csv
report        measures against the strongest classical      -> report.txt
cost          pool, classical and new measures: seconds     -> cost.csv
synthetic     controlled factors (separate experiment)      -> synthetic/
localisation  planted conflicts                             -> synthetic/
ablation      pool ablation and window components           -> ablation_*.csv
timing        every measure computed alone, on a subset     -> standalone_timing/
rank_metrics  Kendall, precision@k, NDCG                    -> rank_metrics_*.csv
statistics    CD diagram, bootstrap CIs, variance parts     -> statistics/
sensitivity   scales, alpha, stride, distance of windows     -> sensitivity/
meta          gain against dataset characteristics          -> meta/
combination   measure correlations, rank ensembles          -> combination/
embedding     2-D hardness embedding                        -> embedding/
in_sample     report again without in-sample measures        -> in_sample/
label_noise   flipped labels at known positions             -> label_noise/
utility       pruning the hardest training series           -> utility/
paper         tables, numbers, figures and main.pdf         -> paper/
LIST
}

if [[ "${1:-}" == "--list" ]]; then describe; exit 0; fi

# ---- presentation ---------------------------------------------------------------------------
BOLD=$'\033[1m'; DIM=$'\033[2m'; RED=$'\033[31m'; GREEN=$'\033[32m'
YELLOW=$'\033[33m'; CYAN=$'\033[36m'; RESET=$'\033[0m'
WIDTH=78
rule() { local i; for ((i = 0; i < WIDTH; i++)); do printf '%s' "${1:-─}"; done; }

duration() {  # 135 -> 2m 15s
  local s=$1
  if (( s >= 3600 )); then printf '%dh %02dm %02ds' $((s/3600)) $((s%3600/60)) $((s%60))
  elif (( s >= 60 )); then printf '%dm %02ds' $((s/60)) $((s%60))
  else printf '%ds' "$s"; fi
}

ORDER=(inventory experiment report cost synthetic localisation ablation timing rank_metrics statistics
       sensitivity meta combination embedding in_sample label_noise utility paper)
stage_info() { describe | awk -v s="$1" '$1 == s { sub(/^[^ ]+ +/, ""); sub(/ +->.*/, ""); print }'; }

REQUESTED=("$@")
for stage in ${REQUESTED[@]+"${REQUESTED[@]}"}; do
  if [[ " ${ORDER[*]} " != *" $stage "* ]]; then
    echo "${RED}unknown stage: $stage${RESET} (see scripts/reproduce.sh --list)" >&2; exit 2
  fi
done
wanted() {
  if [[ ${#REQUESTED[@]} -eq 0 ]]; then return 0; fi
  local stage
  for stage in "${REQUESTED[@]}"; do [[ "$stage" == "$1" ]] && return 0; done
  return 1
}
SELECTED=()
for stage in "${ORDER[@]}"; do if wanted "$stage"; then SELECTED+=("$stage"); fi; done
TOTAL=${#SELECTED[@]}

py() { poetry run python -W ignore -m "$@"; }

note() { echo "${DIM}  $*${RESET}"; }

stage_inventory() {
  py tsihm.data --out "$ARTIFACTS/datasets.csv" | tee "$ARTIFACTS/datasets.txt"
}

stage_experiment() {
  note "seeds: $SEEDS; cost cap n^2*T: ${MAX_COST:-none}; series cap: ${MAX_INSTANCES:-none}"
  py study.experiment --seeds $SEEDS --out "$ARTIFACTS" --jobs "$JOBS" \
    ${CAP_FLAG[@]+"${CAP_FLAG[@]}"} ${FAST_FLAG[@]+"${FAST_FLAG[@]}"}
}

stage_report() {
  py study.analysis.report "$ARTIFACTS" | tee "$ARTIFACTS/report.txt"
}

stage_cost() {
  py study.analysis.cost "$ARTIFACTS" --seeds $SEEDS
}

stage_synthetic() {
  note "seeds: $SEEDS"
  mkdir -p "$SYNTHETIC"
  py study.validation factors --seeds $SEEDS --out "$ARTIFACTS" ${FAST_FLAG[@]+"${FAST_FLAG[@]}"} \
    | tee "$SYNTHETIC/factors.txt"
}

stage_localisation() {
  note "seeds: $SEEDS"
  mkdir -p "$SYNTHETIC"
  py study.validation localisation --seeds $SEEDS --out "$ARTIFACTS" | tee "$SYNTHETIC/localisation.txt"
}

stage_ablation() {
  note "1/2 pool"
  py study.analysis.ablation pool "$ARTIFACTS" --seeds $SEEDS | tee "$ARTIFACTS/ablation_pool.txt"
  note "2/2 mTLSC components"
  py study.analysis.ablation components "$ARTIFACTS" --seeds $SEEDS | tee "$ARTIFACTS/ablation_components.txt"
}

stage_timing() {
  note "ECG200 GunPoint Trace ArrowHead FaceFour, seed 0"
  py study.analysis.timing --datasets ECG200 GunPoint Trace ArrowHead FaceFour --seeds 0 \
    --repeats 1 --out "$ARTIFACTS/standalone_timing"
}

stage_analysis() {  # a module of study.analysis that only reads the artifacts
  py "study.analysis.$1" "$ARTIFACTS" --seeds $SEEDS
}
stage_rank_metrics() { stage_analysis rank_metrics; }
stage_statistics()   { stage_analysis statistics; }
stage_sensitivity()  { stage_analysis sensitivity; }
stage_meta()         { stage_analysis meta; }
stage_combination()  { stage_analysis combination; }
stage_embedding()    { stage_analysis embedding; }
stage_in_sample()    { stage_analysis in_sample; }

stage_label_noise() {
  py study.validation.label_noise --seeds $SEEDS --out "$ARTIFACTS"
}

stage_utility() {
  py study.validation.utility --seeds $SEEDS --out "$ARTIFACTS"
}

stage_paper() {
  py study.paper "$ARTIFACTS" --seeds $SEEDS
  (cd paper && latexmk -pdf -interaction=nonstopmode main.tex > /dev/null && echo "${GREEN}paper/main.pdf${RESET}")
}

# ---- driver ---------------------------------------------------------------------------------
mkdir -p "$ARTIFACTS"

echo
echo "${BOLD}${CYAN}$(rule ━)${RESET}"
echo "${BOLD}  Time-series instance hardness · reproduction${RESET}"
echo "${BOLD}${CYAN}$(rule ━)${RESET}"
echo "  ${DIM}stages${RESET}     ${SELECTED[*]}"
echo "  ${DIM}seeds${RESET}      $SEEDS"
echo "  ${DIM}artifacts${RESET}  $ARTIFACTS   ${DIM}jobs${RESET} $JOBS${FAST_FLAG[@]+   ${YELLOW}fast pool${RESET}}"
echo "  ${DIM}started${RESET}    $(date '+%Y-%m-%d %H:%M:%S')"

NAMES=(); STATUS=(); TIMES=()
RUN_START=$SECONDS
FAILED=""
n=0
for stage in "${SELECTED[@]}"; do
  n=$((n + 1))
  echo
  echo "${BOLD}${CYAN}┏$(rule ━)${RESET}"
  echo "${BOLD}${CYAN}┃${RESET} ${BOLD}[$n/$TOTAL] $stage${RESET}  ${DIM}$(stage_info "$stage")${RESET}"
  echo "${BOLD}${CYAN}┗$(rule ━)${RESET}"
  t0=$SECONDS
  if "stage_$stage"; then
    state=done
  else
    state=failed
  fi
  elapsed=$((SECONDS - t0))
  NAMES+=("$stage"); STATUS+=("$state"); TIMES+=("$elapsed")
  case $state in
    done)    echo "${GREEN}✓ $stage${RESET} ${DIM}finished in $(duration $elapsed)${RESET}" ;;
    failed)  echo "${RED}✗ $stage failed after $(duration $elapsed)${RESET}"; FAILED=$stage; break ;;
  esac
  if (( n < TOTAL )); then
    echo "${DIM}  overall: $n/$TOTAL stages, $(duration $((SECONDS - RUN_START))) elapsed${RESET}"
  fi
done

echo
echo "${BOLD}$(rule ━)${RESET}"
echo "${BOLD}  Summary${RESET}"
echo "${BOLD}$(rule ━)${RESET}"
for i in "${!NAMES[@]}"; do
  case ${STATUS[$i]} in
    done)    mark="${GREEN}✓${RESET}" ;;
    *)       mark="${RED}✗${RESET}" ;;
  esac
  printf '  %s  %-14s %-8s %10s\n' "$mark" "${NAMES[$i]}" "${STATUS[$i]}" "$(duration "${TIMES[$i]}")"
done
echo "${DIM}$(rule ─)${RESET}"
printf '     %-14s %-8s %10s\n' "total" "" "$(duration $((SECONDS - RUN_START)))"
if [[ -n "$FAILED" ]]; then
  echo
  echo "${RED}${BOLD}Stopped at '$FAILED'.${RESET} Fix it and run ${BOLD}scripts/reproduce.sh${RESET} again: finished work is resumed from disk."
  exit 1
fi
echo
echo "${GREEN}${BOLD}All selected stages finished.${RESET}"

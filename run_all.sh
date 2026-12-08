#!/usr/bin/env bash
# The whole study: the real datasets, then, as a separate experiment, the synthetic ones.
#
#   1. real       the 17 UCR datasets      -> $OUT/seed=<seed>/<dataset>/
#   2. report     compares the measures    (reads only the real datasets)
#   3. synthetic  23 controlled conditions -> $OUT/synthetic/seed=<seed>/<condition>/
#   4. mechanism  localisation of the temporal profile on planted conflicts
#
# Every step resumes from what is on disk: rerun the script after an interruption. To redo one
# dataset or condition, delete its folder. Examples:
#   ./run_all.sh                       # the five seeds of the protocol, full pool, all measures (days)
#   SEEDS="0" ./run_all.sh             # one seed
#   FAST=1 ./run_all.sh                # three-member pool, for a smoke run
#   SEEDS="13" OUT=artifacts_13 ./run_all.sh
set -euo pipefail

SEEDS="${SEEDS:-0 13 42 121 1050}"
OUT="${OUT:-artifacts}"
FAST_FLAG=()
if [[ "${FAST:-0}" == "1" ]]; then FAST_FLAG=(--fast); fi

mkdir -p "$OUT/synthetic"

# $SEEDS is deliberately unquoted: it expands to one argument per seed.
run() { poetry run python -W ignore -m "$@"; }

echo "== 1/4 real datasets (seeds $SEEDS)"
run tsihm.experiment --seeds $SEEDS --out "$OUT" ${FAST_FLAG[@]+"${FAST_FLAG[@]}"}

echo "== 2/4 comparison over the real datasets"
run tsihm.report "$OUT" | tee "$OUT/report.txt"

echo "== 3/4 synthetic experiment (seeds $SEEDS)"
run tsihm.validation factors --seeds $SEEDS --out "$OUT" ${FAST_FLAG[@]+"${FAST_FLAG[@]}"} | tee "$OUT/synthetic/factors.txt"

echo "== 4/4 localisation on planted conflicts"
run tsihm.validation localisation --seeds $SEEDS --out "$OUT" | tee "$OUT/synthetic/localisation.txt"

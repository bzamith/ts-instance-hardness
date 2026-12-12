#!/usr/bin/env bash
# Runs the datasets of one list, several at a time, each in its own folder under shards/.
#
#   scripts/run_list.sh scripts/distribution/bulk.txt 40
#   scripts/run_list.sh scripts/distribution/giant_1.txt 2
#
# The second argument is how many datasets run at once. Every dataset keeps all its seeds in one
# process (they share the seed-independent measures), and has its own --out so no two processes
# write the same file. Run it again after an interruption: what is on disk is kept.
#
#   SEEDS="0 13 42"    seeds of the protocol
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

LIST="${1:?usage: run_list.sh <list.txt> <parallel>}"
PARALLEL="${2:?usage: run_list.sh <list.txt> <parallel>}"
export SEEDS="${SEEDS:-0 13 42}"
# one thread per process: the parallelism is across datasets, not inside them
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p shards logs

one() {
  poetry run python -W ignore -m study.experiment --seeds $SEEDS --datasets "$1" \
    --out "shards/$1" > "logs/$1.log" 2>&1 && echo "done  $1" || echo "FAILED $1 (see logs/$1.log)"
}
export -f one
grep -v '^$' "$LIST" | xargs -P "$PARALLEL" -I{} bash -c 'one {}'

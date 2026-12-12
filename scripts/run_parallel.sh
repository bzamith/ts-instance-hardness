#!/usr/bin/env bash
# Runs the main experiment on a list of datasets, several at a time, with a live progress display.
#
#   scripts/run_parallel.sh scripts/distribution/machine_1.txt 6
#
# The second argument is how many datasets run at once. Every dataset is its own process, with all
# its seeds and its own folder under shards/ (log in logs/<dataset>.log). Run it again after an
# interruption: finished datasets are not started again. See study/parallel.py.
#
#   SEEDS="0 13 42 121 1050"    seeds of the protocol
#   MAX_COST=5e9       skip datasets whose n^2 * length is larger (the criterion of the study)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

[[ $# -eq 2 ]] || { echo "usage: scripts/run_parallel.sh <list.txt> <how many at once>" >&2; exit 2; }
export SEEDS="${SEEDS:-0 13 42 121 1050}"
exec poetry run python -W ignore -m study.parallel "$1" "$2" --max-cost "${MAX_COST:-5e9}"

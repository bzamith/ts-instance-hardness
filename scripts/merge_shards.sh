#!/usr/bin/env bash
# Puts the shards of every machine into one artifacts/ folder and rebuilds the correlation tables.
#
#   scripts/merge_shards.sh shards_machine1 shards_machine2 ...     (each holds one folder per dataset)
#
# Datasets are disjoint between machines, so nothing is overwritten. skipped.csv is the union.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ARTIFACTS="${ARTIFACTS:-artifacts}"
SEEDS="${SEEDS:-0 13 42 121 1050}"
mkdir -p "$ARTIFACTS"
for shards in "$@"; do
  for shard in "$shards"/*/; do
    for seed in "$shard"seed=*/; do
      mkdir -p "$ARTIFACTS/$(basename "$seed")"
      rsync -a "$seed" "$ARTIFACTS/$(basename "$seed")/"
    done
    [[ -f "$shard/skipped.csv" ]] && tail -n +2 "$shard/skipped.csv" >> "$ARTIFACTS/.skipped.new" || true
  done
done
if [[ -f "$ARTIFACTS/.skipped.new" ]]; then
  { echo "dataset,reason"; sort -u "$ARTIFACTS/.skipped.new"; } > "$ARTIFACTS/skipped.csv"
  rm "$ARTIFACTS/.skipped.new"
fi
poetry run python -W ignore -m study.experiment --seeds $SEEDS --out "$ARTIFACTS" --collect-only

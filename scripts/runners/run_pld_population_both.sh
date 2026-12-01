#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

SEED_LIST="${SEEDS:-1,2,3,4,5,6,7,8}"
for DATASET_NAME in cifar10_pretrained dbpedia; do
  echo "Starting controlled PLD-population condition for ${DATASET_NAME}"
  DATASET="$DATASET_NAME" \
  SCALE=n1k \
  ONLY_CONDITION=pld_population \
  SEEDS="$SEED_LIST" \
    uv run python scripts/runners/run_intermediate_canary_audit.py
done

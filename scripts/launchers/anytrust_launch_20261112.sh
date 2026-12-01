#!/bin/bash
# 12 Nov 2026: any-trust reference (m servers, each adding full noise): noise variance x2 and x3,
# fixed noise and ledger recalibration, charges unchanged. For Table 1 / Section 7.3 of the paper.
PY=<repo>/.venv/bin/python
export OMP_NUM_THREADS=1
echo "=== $(date) MobileNet, variance x2 and x3 (C=0.03, lr=0.2)"
cd <repo>
$PY scripts/runners/run_mobilenet_regret.py --output-dir results/mobilenet_final/pace_anytrust --conditions equal,moderate,severe \
  --arms fixed40x2,fixed40x3,recalx2,recalx3 --cut 12 --clip 0.03 --lr 0.2 --jobs 18 > results/mobilenet_final.pace_anytrust.log 2>&1
echo "=== $(date) EMNIST, variance x2"
cd <repo>
C="$PY -u scripts/runners/run_capacity_policy.py --all --jobs 20 --accountant v2 --test-eval"
$C --arms fixed40,capacity_public --setups severe,moderate,equal --variance-ratio 2 --output-dir results/v2-anytrust2-20261112 > v2-anytrust2.launch.log 2>&1
echo "=== $(date) EMNIST, variance x3"
$C --arms fixed40,capacity_public --setups severe,moderate,equal --variance-ratio 3 --output-dir results/v2-anytrust3-20261112 > v2-anytrust3.launch.log 2>&1
echo "=== $(date) done"

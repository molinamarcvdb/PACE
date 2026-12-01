#!/bin/bash
# 12 Nov 2026: device-side fixed counts accounted with PLD (variance 0.88 of the fixed-order
# filter, same count and charges), against the same counts at the filter noise.
# For Section 7.3 of the paper (fair comparison of recalibration with a fixed count).
# Waits for the any-trust queue, then runs MobileNet and EMNIST one after the other.
PY=<repo>/.venv/bin/python
export OMP_NUM_THREADS=1
while pgrep -u "$USER" -f anytrust_launch_20261112.sh > /dev/null; do sleep 60; done
echo "=== $(date) MobileNet, counts 20 and 28 at filter noise, counts 20, 28, 40 at PLD noise (C=0.03, lr=0.2)"
cd <repo>
$PY scripts/runners/run_mobilenet_regret.py --output-dir results/mobilenet_final/pace_counts --conditions equal,moderate,severe \
  --arms fixed20,fixed28,fixed20p,fixed28p,fixed40p --cut 12 --clip 0.03 --lr 0.2 --jobs 18 > results/mobilenet_final.pace_counts.log 2>&1
echo "=== $(date) EMNIST, counts 20, 28, 40 at PLD noise"
cd <repo>
$PY -u scripts/runners/run_capacity_policy.py --all --jobs 20 --accountant v2 --test-eval --arms fixed20,fixed28,fixed40 \
  --setups severe,moderate,equal --variance-ratio 0.88 --output-dir results/v2-pldcount-20261112 > v2-pldcount.launch.log 2>&1
echo "=== $(date) done"

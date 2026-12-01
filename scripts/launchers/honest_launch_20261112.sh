#!/bin/bash
# 12 Nov 2026: fine-tuned MobileNet with every member honest (variance x 4/3), at the PACE setting (C=0.03, lr=0.2).
PY=<repo>/.venv/bin/python
export OMP_NUM_THREADS=1
cd <repo>
echo "=== $(date) all-honest MobileNet runs"
$PY scripts/runners/run_mobilenet_regret.py --output-dir results/mobilenet_final/pace_honest --conditions equal,moderate,severe \
  --arms fixed40h,recalh --cut 12 --clip 0.03 --lr 0.2 --jobs 16 > results/mobilenet_final.pace_honest.log 2>&1
echo "=== $(date) done"

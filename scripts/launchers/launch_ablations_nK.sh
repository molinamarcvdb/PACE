#!/bin/bash
# EMNIST n sweep with K = n/5 (scripts/runners/run_ablation_sweeps.py --sweeps nK), 100 runs, CPU.
cd <repo>
export OMP_NUM_THREADS=1
exec <repo>/.venv/bin/python -u scripts/runners/run_ablation_sweeps.py --all --sweeps nK --jobs 24 --output-dir results/ablations-nK-20261112

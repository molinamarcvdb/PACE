#!/bin/bash
# EMNIST sweeps over epsilon_max, q and n (scripts/runners/run_ablation_sweeps.py), 325 runs, CPU.
cd <repo>
export OMP_NUM_THREADS=1
exec <repo>/.venv/bin/python -u scripts/runners/run_ablation_sweeps.py --all --jobs 20 --output-dir results/ablations-20261112

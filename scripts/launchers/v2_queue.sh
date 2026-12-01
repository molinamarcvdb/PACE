#!/bin/bash
set -u
cd <repo>
PY=<repo>/.venv/bin/python
C="$PY -u scripts/runners/run_capacity_policy.py --all --jobs 24 --accountant v2 --test-eval"
R="$PY -u scripts/runners/run_reference_baselines.py --all --jobs 24 --accountant v2 --test-eval"
step() { echo "=== $(date) START $1"; shift; "$@" > "v2-$STEP.launch.log" 2>&1; rc=$?; echo "=== $(date) EXIT $rc $STEP"; [ $rc -eq 0 ] || exit $rc; }
STEP=core;    step core    $C --arms fixed40,fixed28,capacity_public --output-dir results/v2-core-20261104
STEP=refbase; step refbase $R --arms unenforced_mean,local_dp,unenforced_planned,pace_mean --output-dir results/v2-refbase-20261104
STEP=floor43; step floor43 $C --arms fixed40,capacity_public --setups severe,moderate,equal --variance-ratio 4/3 --output-dir results/v2-floor43-20261104
STEP=floor107; step floor107 $C --arms fixed40,capacity_public --setups severe,moderate,equal --variance-ratio 10/7 --output-dir results/v2-floor107-20261104
STEP=q1;      step q1      $R --arms pace_reference --q 1 --output-dir results/v2-q1-20261104
STEP=heldout; step heldout $C --arms fixed40,fixed28,capacity_public --seeds 19,20,21,22,23 --output-dir results/v2-heldout-20261104
echo "=== $(date) QUEUE DONE"

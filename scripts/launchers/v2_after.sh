#!/bin/bash
cd <repo>
until grep -q "QUEUE DONE\|EXIT [1-9]" v2_queue.log; do sleep 60; done
echo "=== $(date) START adaptive"
<repo>/.venv/bin/python -u scripts/runners/run_reference_baselines.py --all --jobs 15 --arms pace_adaptive --accountant v2 --test-eval --output-dir results/v2-adaptive-20261104 > v2-adaptive.launch.log 2>&1
echo "=== $(date) EXIT $? adaptive"

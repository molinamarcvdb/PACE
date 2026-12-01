#!/bin/bash
# 13 Nov 2026, overnight. Gemma/Sentiment140 at the PACE setting (C=0.1, lr=1.0), seeds 14-18:
# 1) anytrust reference with two servers (variance x2): fixed40x2 and recalx2, for Table 4.
# 2) device-side counts accounted with PLD (variance x0.88): fixed20p, fixed28p, fixed40p, for Section 7.3.
G=<project>
cd $G/code || exit 1
export OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R="../.venv/bin/python scripts/runners/run_mobilenet_regret.py --dataset sent140 --device cuda \
   --data-dir $G/data/sent140 --gemma-cache-dir $G/cache --eval-every 10 --eval-last 10 --ema-only"
A=$G/runs/final_anytrust2
P=$G/runs/final_counts_pld
log() { echo "=== $(date "+%F %T") $*"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; }
retry() { for attempt in 1 2 3 4; do "$@" && return 0; log "attempt $attempt failed: $*"; sleep 120; done; return 1; }
log "anytrust, two servers"
retry $R --output-dir $A --conditions equal,moderate,severe --arms fixed40x2,recalx2 \
  --seeds 14,15,16,17,18 --clip 0.1 --lr 1.0 --jobs 3 >> $A.log 2>&1
log "PLD-accounted counts"
retry $R --output-dir $P --conditions equal,moderate,severe --arms fixed20p,fixed28p,fixed40p \
  --seeds 14,15,16,17,18 --clip 0.1 --lr 1.0 --jobs 3 >> $P.log 2>&1
log "done"

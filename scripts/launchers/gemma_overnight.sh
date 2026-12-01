#!/bin/bash
# Gemma 4 E2B / Sent140 overnight (2026-11-10), same protocol as the MobileNet table.
# 1) Pre-registered tuning of fixed-noise PACE (fixed40): severe disparity, validation accuracy
#    (EMA, last ten releases), pilot seeds 97-99, C in {0.03, 0.1} x local lr in {1, 2, 4}.
#    (Pilot on seed 99: C = 0.3 oscillated; the best lr, 2, sat at the top edge.)
# 2) Audited final runs on seeds 14-18, equal/moderate/severe: nonprivate, fixed40 and recal,
#    all at the PACE setting (non-private shares PACE's clipping, as on CIFAR-10).
G=<project>
cd $G/code || exit 1
export OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R="../.venv/bin/python scripts/runners/run_mobilenet_regret.py --dataset sent140 --device cuda \
   --data-dir $G/data/sent140 --gemma-cache-dir $G/cache --eval-every 10 --eval-last 10 --ema-only"
T=$G/runs/tune
F=$G/runs/final
log() { echo "=== $(date '+%F %T') $*"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; }

retry() {  # runs are resumable: finished files are skipped, so a failed pool (e.g. OOM) just reruns
  for attempt in 1 2 3 4; do "$@" && return 0; log "attempt $attempt failed: $*"; sleep 120; done
  return 1
}

log "tuning"
for C in 0.03 0.1; do
  for LR in 1.0 2.0 4.0; do
    retry $R --output-dir $T/c${C}_lr${LR} --conditions severe --arms fixed40 --seeds 97,98,99 \
      --clip $C --lr $LR --jobs 3 >> $T.c${C}_lr${LR}.log 2>&1
  done
done

SEL=$(../.venv/bin/python - <<'PYEOF'
import glob, json, os
import numpy as np
T = os.path.expanduser("<gemma>/runs/tune")
table = {}
for d in sorted(glob.glob(T + "/c*_lr*")):
    files = sorted(glob.glob(d + "/severe__fixed40__seed*.json"))
    vals = [float(np.mean([r["ema_accuracy"] for r in json.load(open(f))["releases"]][-10:])) for f in files]
    if len(vals) == 3:
        table[os.path.basename(d)] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "seeds": vals}
best = max(table, key=lambda k: table[k]["mean"])
json.dump({"best": best, "table": table}, open(T + "/selection.json", "w"), indent=1)
c, lr = best[1:].split("_lr")
print(c, lr)
PYEOF
)
read C LR <<< "$SEL"
[ -n "$LR" ] || { log "selection failed"; exit 1; }
log "selected C=$C lr=$LR"

log "final audited runs"
retry $R --output-dir $F --conditions equal,moderate,severe --arms fixed40,nonprivate,recal \
  --seeds 14,15,16,17,18 --clip $C --lr $LR --jobs 3 >> $F.log 2>&1
log "done"

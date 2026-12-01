#!/bin/bash
# 12 Nov 2026, for the mock review of the same day (points E1 and E2):
# 1) Gemma/Sentiment140 with every member honest (variance x 4/3): fixed40h and recalh at the PACE setting (C=0.1, lr=1.0).
# 2) A non-private reference tuned for itself: validation accuracy (EMA, last ten evaluated releases),
#    pilot seeds 97-99, severe disparity, C in {0.03, 0.1, 0.3} x local lr in {1, 2, 4}.
# 3) Final non-private runs at the selected setting, seeds 14-18, equal/moderate/severe.
G=<project>
cd $G/code || exit 1
export OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R="../.venv/bin/python scripts/runners/run_mobilenet_regret.py --dataset sent140 --device cuda \
   --data-dir $G/data/sent140 --gemma-cache-dir $G/cache --eval-every 10 --eval-last 10 --ema-only"
H=$G/runs/final_honest
T=$G/runs/tune_nonprivate
F=$G/runs/final_nonprivate_tuned
log() { echo "=== $(date '+%F %T') $*"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; }
retry() {  # runs are resumable: finished files are skipped, so a failed pool (e.g. OOM) just reruns
  for attempt in 1 2 3 4; do "$@" && return 0; log "attempt $attempt failed: $*"; sleep 120; done
  return 1
}

log "all-honest runs"
retry $R --output-dir $H --conditions equal,moderate,severe --arms fixed40h,recalh \
  --seeds 14,15,16,17,18 --clip 0.1 --lr 1.0 --jobs 3 >> $H.log 2>&1

log "non-private tuning"
for C in 0.03 0.1 0.3; do
  for LR in 1.0 2.0 4.0; do
    retry $R --output-dir $T/c${C}_lr${LR} --conditions severe --arms nonprivate --seeds 97,98,99 \
      --clip $C --lr $LR --jobs 3 >> $T.c${C}_lr${LR}.log 2>&1
  done
done

SEL=$(../.venv/bin/python - <<'PYEOF'
import glob, json, os
import numpy as np
T = os.path.expanduser("<gemma>/runs/tune_nonprivate")
table = {}
for d in sorted(glob.glob(T + "/c*_lr*")):
    files = sorted(glob.glob(d + "/severe__nonprivate__seed*.json"))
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
log "selected non-private C=$C lr=$LR"

log "final tuned non-private runs"
retry $R --output-dir $F --conditions equal,moderate,severe --arms nonprivate \
  --seeds 14,15,16,17,18 --clip $C --lr $LR --jobs 3 >> $F.log 2>&1
log "done"

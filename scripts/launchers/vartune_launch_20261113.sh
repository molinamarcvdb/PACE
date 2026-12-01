#!/bin/bash
# 13 Nov 2026, overnight. Reviewer point: the rows at variance x4/3 (PACE, every member honest) and
# x2 (two anytrust servers) reuse the clipping norm and learning rate tuned at the target noise.
# Tune each variance level for itself (fixed noise, severe, pilot seeds 97-99, validation EMA accuracy
# over the last ten releases), then rerun seeds 14-18 at any setting that differs from C=0.03, lr=0.2.
PY=<repo>/.venv/bin/python
export OMP_NUM_THREADS=1
cd <repo>
T=results/mobilenet_vartune
for ARM in fixed40 fixed40h fixed40x2; do
  for C in 0.01 0.03 0.1; do
    for LR in 0.1 0.2 0.5; do
      $PY scripts/runners/run_mobilenet_regret.py --output-dir $T/$ARM/c${C}_lr${LR} --conditions severe \
        --arms $ARM --seeds 97,98,99 --cut 12 --clip $C --lr $LR --jobs 18 >> $T.log 2>&1
    done
  done
  echo "=== $(date) tuned $ARM"
done
$PY - <<"PYEOF" > $T/selection.txt
import glob, json, os, statistics as st
T = "results/mobilenet_vartune"
out = {}
for arm in ("fixed40", "fixed40h", "fixed40x2"):
    table = {}
    for d in sorted(glob.glob(f"{T}/{arm}/c*_lr*")):
        vals = [st.mean([r["ema_accuracy"] for r in json.load(open(f))["releases"] if r.get("ema_accuracy") is not None][-10:])
                for f in sorted(glob.glob(d + "/severe__*__seed*.json"))]
        if len(vals) == 3:
            table[os.path.basename(d)] = {"mean": st.mean(vals), "sd": st.stdev(vals)}
    best = max(table, key=lambda k: table[k]["mean"])
    out[arm] = {"best": best, "table": table}
    c, lr = best[1:].split("_lr")
    print(arm, c, lr)
json.dump(out, open(T + "/selection.json", "w"), indent=1)
PYEOF
cat $T/selection.txt
while read ARM C LR; do
  [ "$C" = "0.03" ] && [ "$LR" = "0.2" ] && { echo "=== $ARM keeps C=0.03 lr=0.2"; continue; }
  case $ARM in fixed40) ARMS=fixed40,recal;; fixed40h) ARMS=fixed40h,recalh;; fixed40x2) ARMS=fixed40x2,recalx2;; esac
  echo "=== $(date) final $ARMS at C=$C lr=$LR"
  $PY scripts/runners/run_mobilenet_regret.py --output-dir results/mobilenet_final/tuned_$ARM --conditions equal,moderate,severe \
    --arms $ARMS --cut 12 --clip $C --lr $LR --jobs 18 >> results/mobilenet_final.tuned_$ARM.log 2>&1
done < $T/selection.txt
echo "=== $(date) done"

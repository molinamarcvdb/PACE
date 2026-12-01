#!/bin/bash
# Pre-registered tuning (2026-11-10): severe disparity, validation accuracy (EMA, last ten releases),
# pilot seeds 97-99, rectangular grid C in {0.03,0.1,0.3} x local lr in {0.1,0.2,0.5,1.0}.
# Tuned separately: fixed-noise PACE (fixed40), population calibration (popcal), local DP (localdp).
# nonprivate, nocheck40 and recal inherit the PACE setting (same clipping isolates the noise / the checks).
# Then audited final runs on reporting seeds 14-18, equal/moderate/severe.
cd <repo>
PY=<repo>/.venv/bin/python
export OMP_NUM_THREADS=1
T=results/mobilenet_tune
F=results/mobilenet_final
mkdir -p $T $F
echo "=== $(date) tuning"
for C in 0.03 0.1 0.3; do for LR in 0.1 0.2 0.5 1.0; do
  $PY scripts/runners/run_mobilenet_regret.py --output-dir $T/c${C}_lr${LR} --conditions severe \
    --arms fixed40,popcal,localdp --seeds 97,98,99 --cut 12 --clip $C --lr $LR --jobs 2 > $T.c${C}_lr${LR}.log 2>&1 &
done; done
wait
$PY - <<'PYEOF'
import glob, json, os
import numpy as np
T = "results/mobilenet_tune"
table = {}
for d in sorted(glob.glob(T + "/c*_lr*")):
    c, lr = os.path.basename(d)[1:].split("_lr")
    for arm in ("fixed40", "popcal", "localdp"):
        vals = [float(np.mean([r["ema_accuracy"] for r in json.load(open(f))["releases"]][-10:]))
                for f in sorted(glob.glob(f"{d}/severe__{arm}__seed*.json"))]
        assert len(vals) == 3, (d, arm, len(vals))
        table.setdefault(arm, {})[f"{c}/{lr}"] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                                                 "seeds": vals}
best = {arm: max(t, key=lambda k: t[k]["mean"]) for arm, t in table.items()}
json.dump({"best": best, "table": table}, open(T + "/selection.json", "w"), indent=1)
for group, arm in (("pace", "fixed40"), ("popcal", "popcal"), ("localdp", "localdp")):
    c, lr = best[arm].split("/")
    open(f"{T}/selected_{group}.sh", "w").write(f"C={c}\nLR={lr}\n")
print(best)
PYEOF
[ -f $T/selected_pace.sh ] || { echo "selection failed"; exit 1; }
echo "=== $(date) final audited runs"
. $T/selected_pace.sh
$PY scripts/runners/run_mobilenet_regret.py --output-dir $F/pace --conditions equal,moderate,severe \
  --arms nonprivate,fixed40,nocheck40,recal --cut 12 --clip $C --lr $LR --jobs 18 > $F.pace.log 2>&1 &
. $T/selected_popcal.sh
$PY scripts/runners/run_mobilenet_regret.py --output-dir $F/popcal --conditions equal,moderate,severe \
  --arms popcal --cut 12 --clip $C --lr $LR --jobs 4 > $F.popcal.log 2>&1 &
. $T/selected_localdp.sh
$PY scripts/runners/run_mobilenet_regret.py --output-dir $F/localdp --conditions equal,moderate,severe \
  --arms localdp --cut 12 --clip $C --lr $LR --jobs 4 > $F.localdp.log 2>&1 &
wait
echo "=== $(date) done"

#!/bin/bash
# Amended tuning and all reruns (2026-11-10, after interim tuning results).
# Amendment 1: local DP's best lr sat at the grid edge (0.1), so its grid is extended to lr in {0.01, 0.03}.
# Amendment 2: the non-private reference is tuned on the same grid as an upper bound, instead of inheriting
#   the PACE setting; the no-checks arm (nocheck40) stays at the PACE setting as the like-for-like control.
# Selection rule unchanged: best mean validation accuracy (EMA, last ten releases), severe, pilot seeds 97-99.
# Then: audited main-table runs (seeds 14-18), plateau-gain retuning at the PACE setting, full regret grid.
cd <repo>
PY=<repo>/.venv/bin/python
R="$PY scripts/runners/run_mobilenet_regret.py --cut 12"
export OMP_NUM_THREADS=1
T=results/mobilenet_tune
F=results/mobilenet_final
G=results/mobilenet_regret_v2
mkdir -p $T $F $G

echo "=== $(date) waiting for the registered tuning grid"
until [ "$(ls $T/c*_lr*/severe__*__seed*.json 2>/dev/null | wc -l)" -ge 108 ]; do sleep 30; done
while ps -eo args | grep -q "[m]obilenet_tune/c"; do sleep 10; done

echo "=== $(date) amended tuning"
for C in 0.03 0.1 0.3; do
  for LR in 0.01 0.03; do
    $R --output-dir $T/c${C}_lr${LR} --conditions severe --arms localdp --seeds 97,98,99 --clip $C --lr $LR \
      --jobs 3 > $T.c${C}_lr${LR}.log 2>&1 &
  done
  for LR in 0.1 0.2 0.5 1.0; do
    $R --output-dir $T/c${C}_lr${LR} --conditions severe --arms nonprivate --seeds 97,98,99 --clip $C --lr $LR \
      --jobs 2 > $T.np.c${C}_lr${LR}.log 2>&1 &
  done
done
wait

$PY - <<'PYEOF'
import glob, json, os
import numpy as np
T = "results/mobilenet_tune"
table = {}
for d in sorted(glob.glob(T + "/c*_lr*")):
    c, lr = os.path.basename(d)[1:].split("_lr")
    for arm in ("fixed40", "popcal", "localdp", "nonprivate"):
        files = sorted(glob.glob(f"{d}/severe__{arm}__seed*.json"))
        if not files:
            continue
        vals = [float(np.mean([r["ema_accuracy"] for r in json.load(open(f))["releases"]][-10:])) for f in files]
        assert len(vals) == 3, (d, arm, len(vals))
        table.setdefault(arm, {})[f"{c}/{lr}"] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
                                                 "seeds": vals}
best = {arm: max(t, key=lambda k: t[k]["mean"]) for arm, t in table.items()}
json.dump({"best": best, "table": table,
           "amendments": ["local DP lr grid extended to 0.01 and 0.03 (optimum at edge 0.1)",
                          "non-private tuned on the C x {0.1,0.2,0.5,1.0} grid as an upper bound"]},
          open(T + "/selection.json", "w"), indent=1)
for group, arm in (("pace", "fixed40"), ("popcal", "popcal"), ("localdp", "localdp"), ("nonprivate", "nonprivate")):
    c, lr = best[arm].split("/")
    open(f"{T}/selected_{group}.sh", "w").write(f"C={c}\nLR={lr}\n")
print(best)
PYEOF
[ -f $T/selected_nonprivate.sh ] || { echo "selection failed"; exit 1; }

echo "=== $(date) audited main-table runs"
. $T/selected_pace.sh;       PC=$C; PLR=$LR
$R --output-dir $F/pace --conditions equal,moderate,severe --arms fixed40,nocheck40,recal --clip $PC --lr $PLR \
  --jobs 14 > $F.pace.log 2>&1 &
. $T/selected_nonprivate.sh
$R --output-dir $F/nonprivate --conditions equal,moderate,severe --arms nonprivate --clip $C --lr $LR \
  --jobs 4 > $F.nonprivate.log 2>&1 &
. $T/selected_popcal.sh
$R --output-dir $F/popcal --conditions equal,moderate,severe --arms popcal --clip $C --lr $LR \
  --jobs 4 > $F.popcal.log 2>&1 &
. $T/selected_localdp.sh
$R --output-dir $F/localdp --conditions equal,moderate,severe --arms localdp --clip $C --lr $LR \
  --jobs 4 > $F.localdp.log 2>&1 &
wait

echo "=== $(date) plateau gain at the PACE setting"
P=results/mobilenet_plateau_tune_v2
for g in 0.00025 0.0005 0.001 0.002; do
  $R --output-dir $P/g$g --conditions severe --arms plateau --seeds 97,98,99 --clip $PC --lr $PLR \
    --plateau-gain $g --jobs 3 > $P.g$g.log 2>&1 &
done
wait
GAIN=$($PY - <<'PYEOF'
import glob, json
import numpy as np
scores = {}
for d in sorted(glob.glob("results/mobilenet_plateau_tune_v2/g*")):
    vals = [np.mean([r["ema_accuracy"] for r in json.load(open(f))["releases"]][-10:])
            for f in glob.glob(d + "/severe__plateau__seed*.json")]
    scores[d.split("/g")[-1]] = float(np.mean(vals))
json.dump(scores, open("results/mobilenet_plateau_tune_v2/selection.json", "w"), indent=1)
print(max(scores, key=scores.get))
PYEOF
)
echo "selected plateau gain $GAIN"

echo "=== $(date) regret grid at C=$PC lr=$PLR"
$R --output-dir $G --arms fixed12,fixed15,fixed17,fixed20,fixed23,fixed25,fixed28,fixed32,fixed36,fixed40,recal,recal2 \
  --clip $PC --lr $PLR --jobs 20 > $G.log 2>&1 &
$R --output-dir $G --arms plateau --clip $PC --lr $PLR --plateau-gain $GAIN --jobs 6 > $G.plateau.log 2>&1 &
wait
echo "=== $(date) done"

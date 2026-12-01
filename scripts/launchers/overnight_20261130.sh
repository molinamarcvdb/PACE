#!/bin/bash
# Overnight runs for the EuroS&P 2027 rebuttal, 30 Nov 2026. One queue so that the network
# benchmark runs with the CPU to itself. Outputs in <project>/results.
O=<project>
R=$O/results
PY=<repo>/.venv/bin/python
G=<gemma-project>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
log() { echo "=== $(date '+%F %T') $*"; df -h ~ | tail -1; }
retry() { for a in 1 2 3; do "$@" && return 0; log "attempt $a failed: $*"; sleep 60; done; return 1; }

log "stage 1a: EMNIST non-private, server momentum 0.9 / 0.5 / 0 (all speeds, 5 seeds, test eval)"
(
  cd $O/emnist
  for MOM in 0.9 0.5 0.0; do
    retry $PY scripts/runners/run_reference_baselines.py --all --arms noiseless --server-momentum $MOM \
      --test-eval --accountant v2 --jobs 8 --output-dir $R/emnist_momentum_$MOM \
      --data-dir <repo>/data/federated_emnist >> $R/emnist_momentum_$MOM.log 2>&1
    log "EMNIST momentum $MOM done"
  done
) &
EMNIST=$!

log "stage 1b: Gemma population calibration (GPU, 15 runs at the PACE setting C=0.1, lr=1.0)"
(
  cd $G/code
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  retry ../.venv/bin/python scripts/runners/run_mobilenet_regret.py --dataset sent140 --device cuda \
    --data-dir $G/data/sent140 --gemma-cache-dir $G/cache --eval-every 10 --eval-last 10 --ema-only \
    --output-dir $R/gemma_popcal --conditions equal,moderate,severe --arms popcal \
    --seeds 14,15,16,17,18 --clip 0.1 --lr 1.0 --jobs 3 >> $R/gemma_popcal.log 2>&1
  log "Gemma popcal done"
) &
GEMMA=$!
wait $EMNIST $GEMMA

log "stage 2: network benchmark, alone on the machine"
B=$O/rust/target/release
cd $B
idx=0
for MODEL in "pace128-ring 45054" "pace128-ring-large 494594"; do
  set -- $MODEL; PROF=$1; D=$2
  for K in 200 1000; do
    for CFG in "8 1 0 0" "8 1 1 1" "32 1 9 9"; do
      set -- $CFG; M=$1; FP=$2; DP=$3; OFF=$4
      for NET in "0 0" "25 100" "75 100"; do
        set -- $NET; DEL=$1; MB=$2
        BASE=$((2000 + 600 * idx)); idx=$((idx + 1))
        echo "--- $PROF d=$D K=$K m=$M f_p=$FP d_p=$DP offline=$OFF delay=$DEL mbit=$MB base=$BASE" >> $R/netbench.log
        ./netbench --profile $PROF --d $D --k $K --m $M --f-p $FP --d-p $DP --offline $OFF \
          --delay-ms $DEL --mbit $MB --reps 3 --digest-admission 1 --base-port $BASE \
          >> $R/netbench.jsonl 2>> $R/netbench.log || echo "FAILED $PROF $K $M $DP $DEL" >> $R/netbench.log
      done
    done
  done
done
log "netbench done"

log "stage 3: MobileNet at n=5000, K=1000 (severe, 3 seeds)"
cd $O/mobilenet
retry $PY scripts/runners/run_mobilenet_regret.py --output-dir $R/mobilenet_n5000 --conditions severe \
  --arms popcal,fixed40,recal,fixed40h,recalh --seeds 14,15,16 --cut 12 --clip 0.03 --lr 0.2 \
  --n-clients 5000 --buffer-size 1000 --jobs 12 >> $R/mobilenet_n5000.log 2>&1
log "ALL DONE"

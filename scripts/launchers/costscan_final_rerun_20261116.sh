#!/bin/bash
# Rerun the four network settings that failed with port collisions (base ports overlapped
# the previous run's link ports); bases 3000 apart and below the ephemeral range.
cd <project>/pace || exit 1
O=<project>/results
log() { { echo "[$(date '+%F %T')] $*"; uptime; } >> "$O/QUEUE.log"; }
port=20000
for spec in "494594 32 5" "1000000 32 5" "494594 8 25" "1000000 8 25"; do
  set -- $spec
  log "rerun large d=$1 m=$2 delay=$3 base=$port"
  timeout 1800 ./target/release/netbench --profile pace128-ring-large --d $1 --m $2 --k 200 --delay-ms $3 --mbit 100 \
    --digest-admission 1 --reps 3 --base-port $port >> "$O/netbench.jsonl" 2>> "$O/netbench_rerun.err" || log "FAILED rerun $spec"
  for p in $(pgrep -u "$USER" -f '[t]arget/release/(pace-member|pace-link)'); do kill $p; done
  port=$((port + 3000))
done
log "rerun finished"

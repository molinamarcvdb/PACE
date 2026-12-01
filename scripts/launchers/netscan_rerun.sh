#!/bin/bash
# Stop the stuck sweep (own processes only) and rerun the three missing m=32, RTT 150 ms settings.
kill 1237837 1237835 2>/dev/null
for p in $(pgrep -u "$USER" -f '[p]ace-netscan-20261111/pace/target/release/(pace-member|pace-link)'); do kill $p; done
for p in $(pgrep -u "$USER" -f '[t]arget/release/netbench'); do kill $p; done
sleep 3
cd <project>/pace || exit 1
O=<project>/results
log() { { echo "[$(date '+%F %T')] $*"; uptime; } >> "$O/QUEUE.log"; }
port=40000
for d in 45054 494594 1000000; do
  log "rerun large d=$d m=32 delay=75 base=$port"
  ./target/release/netbench --profile pace128-ring-large --d $d --m 32 --k 200 --delay-ms 75 --mbit 100 \
    --digest-admission 1 --reps 3 --base-port $port >> "$O/netbench.jsonl" 2>> "$O/netbench.err" || log "FAILED d=$d"
  port=$((port + 3000))
done
log "rerun finished"

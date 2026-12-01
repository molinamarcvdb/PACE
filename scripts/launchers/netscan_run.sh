#!/bin/bash
# Network sweep with the final Rust source (2026-11-11): each member in its own process over TCP,
# behind pace-link (one-way delay = RTT/2, 100 Mbit/s per direction), digest admission, K = 200.
cd <project>/pace || exit 1
export PATH=~/.cargo/bin:$PATH
O=<project>/results
mkdir -p "$O"
log() { { echo "[$(date '+%F %T')] $*"; uptime; } >> "$O/QUEUE.log"; }
log "start"
find src tests -name '*.rs' | sort | xargs sha256sum > "$O/source_sha256.txt"
if cargo build --release --bins > "$O/build.log" 2>&1; then log "build ok"; else log "build FAILED"; exit 1; fi
lscpu > "$O/host.txt"
port=7100
run() {  # profile d m delay mbit
  ./target/release/netbench --profile $1 --d $2 --m $3 --k 200 --delay-ms $4 --mbit $5 --digest-admission 1 \
    --reps 3 --base-port $port >> "$O/netbench.jsonl" 2>> "$O/netbench.err" || log "FAILED $*"
  port=$((port + 100))
}
for delay in 0 5 25 75; do
  mbit=100; [ $delay = 0 ] && mbit=0
  for m in 8 32; do
    log "ring d=45054 m=$m delay=$delay"
    run pace128-ring 45054 $m $delay $mbit
    for d in 45054 494594 1000000; do
      log "large d=$d m=$m delay=$delay"
      run pace128-ring-large $d $m $delay $mbit
    done
  done
done
log "finished"

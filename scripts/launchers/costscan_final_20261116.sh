#!/bin/bash
# Cost re-measurement with the final Rust source (voting views and locks, 2026-11-16):
# the 2026-11-10 bench grid, then the 2026-11-11 network sweep.
cd <project>/pace || exit 1
export PATH=~/.cargo/bin:$PATH
O=<project>/results
mkdir -p "$O"
log() { { echo "[$(date '+%F %T')] $*"; uptime; } >> "$O/QUEUE.log"; }
log "start"
find src tests -name '*.rs' | sort | xargs sha256sum > "$O/source_sha256.txt"
if cargo build --release --bins > "$O/build.log" 2>&1; then log "build ok"; else log "build FAILED"; exit 1; fi
if cargo test --release > "$O/test.log" 2>&1; then
  log "tests ok, $(grep -c 'test result: ok' "$O/test.log") suites"
else
  log "tests FAILED"; exit 1
fi
lscpu > "$O/host.txt"
log "paper grid: standard profile"
./target/release/bench --profile pace128-ring --m-app 16777216 --d 1024,10766,45054 --m 8,16,32 --reps 3 \
  > "$O/bench_paper_standard.jsonl" 2>> "$O/bench.err"
log "paper grid: large profile at 1M"
./target/release/bench --profile pace128-ring-large --m-app 16777216 --d 1000000 --m 8 --reps 3 \
  > "$O/bench_paper_large.jsonl" 2>> "$O/bench.err"
log "scaling sweep: large profile"
./target/release/bench --profile pace128-ring-large --m-app 16777216 --d 45054,125000,254000,494594,1000000 \
  --m 8,32 --reps 3 > "$O/bench_scaling_large.jsonl" 2>> "$O/bench.err"
log "bench finished"
# Each run uses ports base..base+m (members) and base+1000.. (link emulator), so a 1000 step
# collides with the previous run; four settings failed this way and were rerun by
# costscan_final_rerun_20261116.sh. Use a larger step when rerunning.
port=20000
run() {  # profile d m delay mbit
  timeout 1800 ./target/release/netbench --profile $1 --d $2 --m $3 --k 200 --delay-ms $4 --mbit $5 \
    --digest-admission 1 --reps 3 --base-port $port >> "$O/netbench.jsonl" 2>> "$O/netbench.err" || log "FAILED $*"
  port=$((port + 1000))
  for p in $(pgrep -u "$USER" -f '[t]arget/release/(pace-member|pace-link)'); do kill $p; done
}
for delay in 0 5 25 75; do
  mbit=100; [ $delay = 0 ] && mbit=0
  for m in 8 32; do
    log "net ring d=45054 m=$m delay=$delay"
    run pace128-ring 45054 $m $delay $mbit
    for d in 45054 494594 1000000; do
      log "net large d=$d m=$m delay=$delay"
      run pace128-ring-large $d $m $delay $mbit
    done
  done
done
log "finished"

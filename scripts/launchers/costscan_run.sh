#!/bin/bash
# Cost re-measurement with the current Rust source (2026-11-10).
cd <project>/pace || exit 1
export PATH=~/.cargo/bin:$PATH
O=<project>/results
mkdir -p "$O"
log() { { echo "[$(date '+%F %T')] $*"; uptime; } >> "$O/QUEUE.log"; }
log "start"
find src tests -name '*.rs' | sort | xargs sha256sum > "$O/source_sha256.txt"
if cargo build --release --bins > "$O/build.log" 2>&1; then log "build ok"; else log "build FAILED"; exit 1; fi
if cargo test --release > "$O/test.log" 2>&1; then
  suites=$(grep -c 'test result: ok' "$O/test.log")
  log "tests ok, $suites suites"
else
  log "tests FAILED"; exit 1
fi
lscpu > "$O/host.txt"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> "$O/host.txt" 2>/dev/null
log "paper grid: standard profile"
./target/release/bench --profile pace128-ring --m-app 16777216 --d 1024,10766,45054 --m 8,16,32 --reps 3 \
  > "$O/bench_paper_standard.jsonl" 2>> "$O/bench.err"
log "paper grid: large profile at 1M"
./target/release/bench --profile pace128-ring-large --m-app 16777216 --d 1000000 --m 8 --reps 3 \
  > "$O/bench_paper_large.jsonl" 2>> "$O/bench.err"
log "scaling sweep: large profile"
./target/release/bench --profile pace128-ring-large --m-app 16777216 --d 45054,125000,254000,494594,1000000 \
  --m 8,32 --reps 3 > "$O/bench_scaling_large.jsonl" 2>> "$O/bench.err"
log "finished"

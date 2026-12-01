#!/bin/bash
# TLC for the PACE vote, 30 Nov 2026. Quick runs now at low priority; the long runs wait until the
# network benchmark of overnight.sh is done, so they do not distort its timings.
O=<project>
cd $O/tla
mkdir -p out
run() {  # name workers cfg module [extra flags]
  local name=$1 w=$2 cfg=$3 mod=$4; shift 4
  echo "=== $(date '+%F %T') start $name"
  nice -n 19 java -XX:+UseParallelGC -Xmx40g -cp tla2tools.jar tlc2.TLC -workers $w -deadlock \
    -checkpoint 60 -metadir out/states_$name "$@" -config $cfg $mod > out/$name.txt 2>&1
  echo "=== $(date '+%F %T') end $name exit=$? : $(grep -E 'No error has been found|is violated|Error:|states generated' out/$name.txt | head -3 | tr '\n' ' ')"
}
# quick checks
run core_m4            6 CoreVote_m4.cfg            PaceCoreVote.tla
run core_m4_handoff    6 CoreVote_m4_handoff.cfg    PaceCoreVote.tla
run core_overbound     6 CoreVote_overbound.cfg     PaceCoreVote.tla
run tp_m4_s1           6 TwoPhase_m4_s1.cfg         PaceTwoPhase.tla
run tp_rollback_lit    6 TwoPhase_rollback_literal.cfg PaceTwoPhase.tla
run tp_reack_lit       6 TwoPhase_reack_literal.cfg PaceTwoPhase.tla
run tp_overbound       6 TwoPhase_overbound.cfg     PaceTwoPhase.tla
run tp_m4_viewchange   6 TwoPhase_m4_viewchange.cfg PaceTwoPhase.tla
# long runs after the netbench stage
until grep -q "netbench done" $O/overnight.log; do sleep 120; done
echo "=== $(date '+%F %T') netbench finished, starting long runs"
run core_m7            12 CoreVote_m7.cfg           PaceCoreVote.tla
run tp_m4_handoff      12 TwoPhase_m4_handoff.cfg   PaceTwoPhase.tla
run tp_m4              14 TwoPhase_m4.cfg           PaceTwoPhase.tla
run tp_live_m4         12 TwoPhaseLive_m4.cfg       PaceTwoPhaseLive.tla -lncheck final
run tp_m7              14 TwoPhase_m7.cfg           PaceTwoPhase.tla
echo "=== $(date '+%F %T') TLC ALL DONE"

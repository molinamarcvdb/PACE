#!/bin/bash
# TLC for the PACE vote, second queue (fixed PaceTwoPhase). Short checks now at low priority with
# 2 workers; the long runs wait until the network benchmark of overnight.sh is done.
O=<project>
cd $O/tla
mkdir -p out2
run() {  # name workers cfg module [extra flags]
  local name=$1 w=$2 cfg=$3 mod=$4; shift 4
  echo "=== $(date '+%F %T') start $name"
  nice -n 19 java -XX:+UseParallelGC -Xmx40g -cp tla2tools.jar tlc2.TLC -workers $w -deadlock \
    -checkpoint 60 -metadir out2/states_$name "$@" -config $cfg $mod > out2/$name.txt 2>&1
  echo "=== $(date '+%F %T') end $name exit=$? : $(grep -E 'No error has been found|is violated|Error:|distinct states found' out2/$name.txt | head -3 | tr '\n' ' ')"
}
run tp_overbound      2 TwoPhase_overbound.cfg        PaceTwoPhase.tla
run tp_rollback_lit   2 TwoPhase_rollback_literal.cfg PaceTwoPhase.tla
run tp_reack_lit      2 TwoPhase_reack_literal.cfg    PaceTwoPhase.tla
run core_m7           2 CoreVote_m7.cfg               PaceCoreVote.tla
run tp_m4_s1          2 TwoPhase_m4_s1.cfg            PaceTwoPhase.tla
until grep -q "netbench done" $O/overnight.log; do sleep 120; done
echo "=== $(date '+%F %T') netbench finished, starting long runs"
run tp_m7             14 TwoPhase_m7.cfg              PaceTwoPhase.tla
run tp_m4_viewchange  14 TwoPhase_m4_viewchange.cfg   PaceTwoPhase.tla
run tp_m4_handoff     14 TwoPhase_m4_handoff.cfg      PaceTwoPhase.tla
run tp_live_m4        14 TwoPhaseLive_m4.cfg          PaceTwoPhaseLive.tla -lncheck final
run tp_m4_s2_v2       14 TwoPhase_m4_s2_v2.cfg        PaceTwoPhase.tla
echo "=== $(date '+%F %T') TLC ALL DONE"

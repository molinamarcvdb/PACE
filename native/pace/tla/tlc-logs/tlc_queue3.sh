#!/bin/bash
# TLC for the PACE vote, third queue: the ReAck switch separates the code's re-acknowledgement
# (ReAck = TRUE, "_code" configurations) from the proposed fix (ReAck = FALSE, "_fixed").
O=<project>
cd $O/tla
mkdir -p out3
run() {  # name workers cfg module [extra flags]
  local name=$1 w=$2 cfg=$3 mod=$4; shift 4
  echo "=== $(date '+%F %T') start $name"
  nice -n 19 java -XX:+UseParallelGC -Xmx40g -cp tla2tools.jar tlc2.TLC -workers $w -deadlock \
    -checkpoint 60 -metadir out3/states_$name "$@" -config $cfg $mod > out3/$name.txt 2>&1
  echo "=== $(date '+%F %T') end $name exit=$? : $(grep -E 'No error has been found|is violated|Error:|distinct states found' out3/$name.txt | head -3 | tr '\n' ' ')"
}
run tp_m4_s1_fixed  2 TwoPhase_m4_s1_fixed.cfg  PaceTwoPhase.tla
run tp_m4_s1_code   2 TwoPhase_m4_s1_code.cfg   PaceTwoPhase.tla
until grep -q "netbench done" $O/overnight.log; do sleep 120; done
echo "=== $(date '+%F %T') netbench finished, starting long runs"
run tp_m7_fixed          14 TwoPhase_m7_fixed.cfg          PaceTwoPhase.tla
run tp_m4_viewchange_fx  14 TwoPhase_m4_viewchange_fixed.cfg PaceTwoPhase.tla
run tp_m4_handoff_fixed  14 TwoPhase_m4_handoff_fixed.cfg  PaceTwoPhase.tla
run tp_live_m4_fixed     14 TwoPhaseLive_m4_fixed.cfg      PaceTwoPhaseLive.tla -lncheck final
run tp_m4_s2_v2_fixed    14 TwoPhase_m4_s2_v2_fixed.cfg    PaceTwoPhase.tla
run tp_m4_s2_v2_code     14 TwoPhase_m4_s2_v2_code.cfg     PaceTwoPhase.tla
echo "=== $(date '+%F %T') TLC ALL DONE"

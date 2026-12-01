"""Numbers from the runs of 30 Nov 2026 (scripts/launchers/overnight_20261130.sh).

- Appendix G, "Staleness and equal speeds": non-private EMNIST at server momentum
  0.9, 0.5 and 0, test accuracy of the EMA model averaged over the last ten releases.
- Table 5, Gemma population-calibration row: printed by finetuned_tables.py, which
  reads overnight-20261130/gemma_popcal; repeated here for convenience.
- Appendix L, "Population size": MobileNet at n = 5000, K = 1000 (severe, seeds 14-16).
- Appendix H, "Larger buffers and silent members" and Section 6.5: median release
  time and member ingress over the three repetitions of each netbench configuration.

Run from the repository root after scripts/unpack_results.sh:

  python scripts/analysis/overnight_20261130.py
"""
from __future__ import annotations

import collections
import glob
import json
import math
import os
import statistics as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                    "results", "overnight-20261130")
SPEEDS = ("severe", "moderate", "equal")


def last10(p):
    vals = [r.get("ema_test_accuracy") for r in p["releases"][-10:]]
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return 100 * st.mean(vals)


def runs_in(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, d, "*__seed*.json"))):
        name = os.path.basename(f)[:-5]
        speed, arm, seed = name.split("__")
        out[(speed, arm, int(seed[4:]))] = json.load(open(f))
    return out


def cells(runs, arm, seeds):
    out = []
    for s in SPEEDS:
        v = [last10(runs[(s, arm, i)]) for i in seeds if (s, arm, i) in runs]
        if v:
            sd = f"±{st.stdev(v):.2f}" if len(v) > 1 else ""
            out.append(f"{s} {st.mean(v):6.2f}{sd} (n={len(v)})")
    return " | ".join(out)


print("EMNIST non-private, EMA test accuracy over the last ten releases (seeds 14-18)")
for mom in ("0.9", "0.5", "0.0"):
    print(f"  momentum {mom}: {cells(runs_in(f'emnist_momentum_{mom}'), 'noiseless', range(14, 19))}")

print("\nGemma, population calibration (seeds 14-18)")
gemma = runs_in("gemma_popcal")
print(f"  {cells(gemma, 'popcal', range(14, 19))}")
sev = [p for (s, a, _), p in gemma.items() if s == "severe" and a == "popcal"]
print(f"  severe: over cap {st.mean(100 * p['over_cap_fraction'] for p in sev):.1f}%, "
      f"max eps {st.mean(p['max_epsilon'] for p in sev):.2f}")

print("\nMobileNet at n = 5000, K = 1000, severe disparity (seeds 14-16)")
mob = runs_in("mobilenet_n5000")
for arm in ("popcal", "fixed40", "recal", "fixed40h", "recalh"):
    if any(k[1] == arm for k in mob):
        extra = ""
        if arm == "popcal":
            ps = [p for (s, a, _), p in mob.items() if a == arm]
            extra = f"   over cap {st.mean(100 * p['over_cap_fraction'] for p in ps):.1f}%"
        print(f"  {arm:9s} {cells(mob, arm, range(14, 17))}{extra}")

print("\nnetbench: median over repetitions (profile, K, m, f_p, d_p, offline, delay ms)")
groups = collections.defaultdict(list)
for line in open(os.path.join(ROOT, "netbench.jsonl")):
    r = json.loads(line)
    groups[(r["profile"], r["k"], r["m"], r["f_p"], r["d_p"], r["offline"], r["delay_ms"])].append(r)
for key in sorted(groups):
    rs = groups[key]
    wall = st.median(r["wall_ms"] for r in rs) / 1000
    mib = st.median(r["to_each_member_mib"] for r in rs)
    att = max(r["attempts"] for r in rs)
    print(f"  {key[0]:19s} K={key[1]:<5d} m={key[2]:<3d} f_p={key[3]} d_p={key[4]} offline={key[5]} "
          f"delay={key[6]:>4.0f}  {wall:6.1f} s  {mib:7.1f} MiB/member  max attempts {att}")

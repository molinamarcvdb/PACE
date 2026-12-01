"""MobileNet and Gemma rows of Table 4, and the fine-tuned differences quoted in Section 7.3.

Readout, as for EMNIST: test accuracy of the EMA model averaged over the last ten
releases (x100), mean +- s.d. over seeds 14-18 per speed disparity. Gemma evaluates
the test set only from release 90 on, so a run that ends early is averaged over the
evaluated releases among its last ten. Over cap and max epsilon are for severe
disparity, from the runner's per-run `over_cap_fraction` and `max_epsilon`.

Run from the repository root after scripts/unpack_results.sh:

  python scripts/analysis/finetuned_tables.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
SPEEDS = ("severe", "moderate", "equal")
SEEDS = range(14, 19)


# Two directories hold a non-private arm at different settings, so those arms are
# renamed after their directory.
RENAME = {"nonprivate_paceclip": "nonprivate_paceclip", "final": "nonprivate_paceclip",
          "final_nonprivate_tuned": "nonprivate"}


def load(*dirs):
    runs = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(ROOT, d, "*__seed*.json"))):
            p = json.load(open(f))
            s = p["spec"]
            arm = s["arm"]
            if arm == "nonprivate":
                arm = RENAME.get(os.path.basename(d), arm)
            runs[(s["condition"], arm, s["seed"])] = p
    return runs


def last10(p):
    vals = [r.get("ema_test_accuracy") for r in p["releases"][-10:]]
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return 100 * st.mean(vals)


def row(runs, arm):
    cells = []
    for s in SPEEDS:
        v = [last10(runs[(s, arm, i)]) for i in SEEDS if (s, arm, i) in runs]
        cells.append(f"{st.mean(v):6.2f}±{st.stdev(v):.2f}" if len(v) == len(SEEDS) else "  incomplete ")
    if arm.startswith("nonprivate"):
        return " ".join(cells)
    sev = [runs[("severe", arm, i)] for i in SEEDS if ("severe", arm, i) in runs]
    over = st.mean(100 * p["over_cap_fraction"] for p in sev) if sev else float("nan")
    mx = st.mean(p["max_epsilon"] for p in sev) if sev else float("nan")
    return " ".join(cells) + f"   over {over:5.1f}%  max eps {mx:5.2f}"


def paired(runs, a, b):
    out = []
    for s in SPEEDS:
        x = [last10(runs[(s, a, i)]) - last10(runs[(s, b, i)]) for i in SEEDS
             if (s, a, i) in runs and (s, b, i) in runs]
        out.append(f"{s} {st.mean(x):+.2f}±{st.stdev(x):.2f}" if len(x) == len(SEEDS) else f"{s} incomplete")
    return " | ".join(out)


def arms(runs):
    return sorted({k[1] for k in runs})


MOBILENET = load(*[f"mobilenet/mobilenet_final/{d}" for d in
                   ("nonprivate", "nonprivate_paceclip", "popcal", "localdp", "pace",
                    "pace_honest", "pace_anytrust", "pace_counts")])
GEMMA = load("gemma/final", "gemma/final_honest", "gemma/final_anytrust2",
             "gemma/final_counts_pld", "gemma/final_nonprivate_tuned",
             "overnight-20261130/gemma_popcal")

ROWS = (("Non-private (tuned)", "nonprivate"), ("Non-private at PACE's clipping", "nonprivate_paceclip"),
        ("Population calibration", "popcal"), ("Local DP", "localdp"),
        ("TEE, fixed noise (1)", "fixed40"), ("TEE, recalibration (1)", "recal"),
        ("Anytrust, fixed (2)", "fixed40x2"), ("Anytrust, recal (2)", "recalx2"),
        ("Anytrust, fixed (3)", "fixed40x3"), ("Anytrust, recal (3)", "recalx3"),
        ("PACE, fixed (4/3)", "fixed40h"), ("PACE, recal (4/3)", "recalh"),
        ("No checks, 40 planned", "nocheck40"),
        ("Count 20", "fixed20"), ("Count 28", "fixed28"),
        ("PLD count 20", "fixed20p"), ("PLD count 28", "fixed28p"), ("PLD count 40", "fixed40p"))

for name, runs in (("MobileNet", MOBILENET), ("Gemma", GEMMA)):
    print(f"\n{name}: severe / moderate / equal   (arms present: {', '.join(arms(runs))})")
    for label, arm in ROWS:
        if any(k[1] == arm for k in runs):
            print(f"  {label:32s} {row(runs, arm)}")

print("\nPaired differences quoted in Section 7.3 (mean ± s.d. over seeds)")
for name, runs in (("MobileNet", MOBILENET), ("Gemma", GEMMA)):
    for a, b in (("fixed40h", "fixed40x2"), ("recalh", "recalx2"), ("fixed40h", "fixed40x3"),
                 ("recalh", "recalx3"), ("fixed40h", "fixed40"), ("recalh", "recal"),
                 ("recal", "fixed40"), ("popcal", "fixed40"), ("recal", "fixed20p"),
                 ("recal", "fixed28p"), ("recal", "fixed40p")):
        if any(k[1] == a for k in runs) and any(k[1] == b for k in runs):
            print(f"  {name:9s} {a:10s} - {b:10s} {paired(runs, a, b)}")

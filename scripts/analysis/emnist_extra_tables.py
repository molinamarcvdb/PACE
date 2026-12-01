"""EMNIST rows not covered by v2_tables.py: anytrust references, small and PLD-accounted
fixed counts, held-out seeds and per-buffer calibration (Table 4, Section 7.3, Appendix I).

Same readout as v2_tables.py: EMA test accuracy over the last ten releases (x100).
Run from results/emnist after scripts/unpack_results.sh:

  cd results/emnist && python ../../scripts/analysis/emnist_extra_tables.py
"""
import glob
import json
import os
import statistics as st

SEEDS = range(14, 19)
HELDOUT = range(19, 24)
SPEEDS = ("severe", "moderate", "equal")


def load(*dirs, tag=""):
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*__seed*.json")):
            out[os.path.basename(f)[:-5] + tag] = json.load(open(f))
    return out


def last10(p, key="ema_test_accuracy"):
    return 100 * st.mean(r[key] for r in p["releases"][-10:])


def cell(d, arm, suffix="", tag="", seeds=SEEDS):
    out = []
    for s in SPEEDS:
        v = [last10(d[f"{s}{suffix}__{arm}__seed{i}{tag}"]) for i in seeds
             if f"{s}{suffix}__{arm}__seed{i}{tag}" in d]
        out.append(f"{st.mean(v):6.2f}±{st.stdev(v):.2f}" if len(v) == len(seeds) else "  incomplete ")
    return " ".join(out)


def paired(label, da, a, db, b, suffix="", ta="", tb="", seeds=SEEDS, key="ema_test_accuracy"):
    out = []
    for s in SPEEDS:
        ka = [f"{s}{suffix}__{a}__seed{i}{ta}" for i in seeds]
        kb = [f"{s}{suffix}__{b}__seed{i}{tb}" for i in seeds]
        if not all(k in da for k in ka) or not all(k in db for k in kb):
            out.append(f"{s}: incomplete")
            continue
        x = [last10(da[p], key) - last10(db[q], key) for p, q in zip(ka, kb)]
        out.append(f"{s} {st.mean(x):+.2f}±{st.stdev(x):.2f} ({sum(v > 0 for v in x)}/5)")
    print(f"  {label:40s} " + " | ".join(out))


def releases(d, arm, suffix=""):
    n = [len(d[f"{s}{suffix}__{arm}__seed{i}"]["releases"]) for s in SPEEDS for i in SEEDS
         if f"{s}{suffix}__{arm}__seed{i}" in d]
    return f"releases {min(n)}-{max(n)}" if n else ""


core = load("v2-core-20261104")
floor43 = load("v2-floor43-20261104", tag="@43")
any2 = load("v2-anytrust2-20261112", tag="@x2")
any3 = load("v2-anytrust3-20261112", tag="@x3")
small = load("v2-smallcounts-20261110")
pld = load("v2-pldcount-20261112", "v2-pldcount23-20261113", tag="@pld")
held = load("v2-heldout-20261104")
adapt = load("v2-adaptive-20261104")
refbase = load("v2-refbase-20261104")
allruns = {**core, **floor43, **any2, **any3, **small, **pld, **held, **adapt, **refbase}

print("Anytrust references (Table 4), severe / moderate / equal")
for label, arm, tag in (("two servers, fixed (x2)", "fixed40", "@x2"),
                        ("two servers, recal (x2)", "capacity_public", "@x2"),
                        ("three servers, fixed (x3)", "fixed40", "@x3"),
                        ("three servers, recal (x3)", "capacity_public", "@x3")):
    print(f"  {label:28s} {cell(allruns, arm, tag=tag)}")
paired("PACE fixed (4/3) - two servers", allruns, "fixed40", allruns, "fixed40", ta="@43", tb="@x2")
paired("PACE recal (4/3) - two servers", allruns, "capacity_public", allruns, "capacity_public", ta="@43", tb="@x2")
paired("PACE fixed (4/3) - three servers", allruns, "fixed40", allruns, "fixed40", ta="@43", tb="@x3")
paired("PACE recal (4/3) - three servers", allruns, "capacity_public", allruns, "capacity_public", ta="@43", tb="@x3")

print("\nFixed counts at the filter's noise (Section 7.3, Appendix I)")
for arm in ("fixed17", "fixed20", "fixed23"):
    print(f"  {arm:10s} {cell(allruns, arm)}   with departures {cell(allruns, arm, '_churn')}   "
          f"{releases(allruns, arm, '_churn')}")
for arm in ("fixed17", "fixed20", "fixed23", "fixed28"):
    paired(f"{arm} - fixed40", allruns, arm, allruns, "fixed40")
    paired(f"{arm} - fixed40, departures", allruns, arm, allruns, "fixed40", "_churn")
paired("recal - fixed40", allruns, "capacity_public", allruns, "fixed40")
paired("recal - fixed40, departures", allruns, "capacity_public", allruns, "fixed40", "_churn")

print("\nPLD-accounted fixed counts, variance ratio 0.88 (Section 7.3)")
for arm in ("fixed20", "fixed23", "fixed28", "fixed40"):
    print(f"  PLD {arm:8s} {cell(allruns, arm, tag='@pld')}")
for arm in ("fixed20", "fixed23", "fixed28", "fixed40"):
    paired(f"recal - PLD {arm}", allruns, "capacity_public", allruns, arm, tb="@pld")

print("\nHeld-out seeds 19-23, validation accuracy (Appendix I)")
for a, b in (("fixed28", "fixed40"), ("capacity_public", "fixed40"), ("capacity_public", "fixed28")):
    paired(f"{a} - {b}", held, a, held, b, seeds=HELDOUT, key="ema_accuracy")
    paired(f"{a} - {b}, departures", held, a, held, b, "_churn", seeds=HELDOUT, key="ema_accuracy")
wins = sum(last10(held[f"{s}{c}__capacity_public__seed{i}"], "ema_accuracy") >
           last10(held[f"{s}{c}__fixed28__seed{i}"], "ema_accuracy")
           for s in SPEEDS for c in ("", "_churn") for i in HELDOUT)
print(f"  recal ahead of count 28 in {wins} of 30 paired runs")

print("\nPer-buffer calibration (Appendix G)")
ks = [k for k in adapt if "__pace_adaptive__" in k]
if ks:
    sig = [adapt[k]["releases"][-1]["sigma_over_C"] for k in ks]
    print(f"  final sigma {min(sig):.2f}-{max(sig):.2f}")
    paired("per-buffer - fixed40", adapt, "pace_adaptive", core, "fixed40")

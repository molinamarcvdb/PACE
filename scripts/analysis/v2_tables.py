"""Accountant-v2 EMNIST numbers for Table 4, Section 7.3 and the appendix ablations.

Run from results/emnist after scripts/unpack_results.sh."""
import glob, json, os, statistics as st

SEEDS = range(14, 19)
SPEEDS = ("severe", "moderate", "equal")


def load(*dirs):
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*__seed*.json")):
            out[os.path.basename(f)[:-5]] = json.load(open(f))
    return out


def last10(p, key, deadline=False):
    rows = p["releases"]
    if deadline:
        rows = [r for r in rows if r["time"] <= p["comparison_deadline"]]
    return 100*st.mean(r[key] for r in rows[-10:])


def have(d, arm, suffix=""):
    return all(f"{s}{suffix}__{arm}__seed{i}" in d for s in SPEEDS for i in SEEDS)


v2 = load("v2-core-20261104", "v2-refbase-20261104")
v2.update({k + "@43": v for k, v in load("v2-floor43-20261104").items()})
v2.update({k + "@107": v for k, v in load("v2-floor107-20261104").items()})
q1 = load("v2-q1-20261104")
v1 = load("testeval-20261103", "refbase-testeval-20261104", "refbase-testeval2-20261104", "churn-testeval-20261104")
noiseless = load("refbase-testeval-20261104")

# Charges and schedules must not change with the accountant (fixed counts).
same, diff = 0, []
for k, p in v2.items():
    if "@" in k or k not in v1:
        continue
    a, b = p["releases"], v1[k]["releases"]
    if [r["time"] for r in a] == [r["time"] for r in b] and [r["retired_count"] for r in a] == [r["retired_count"] for r in b]:
        same += 1
    else:
        diff.append(k)
print(f"schedule check: {same} identical, {len(diff)} differ {diff[:4]}")

print("\nsigma (first release) by arm")
for arm in ("fixed40", "fixed28", "unenforced_mean", "local_dp", "pace_mean"):
    ks = [k for k in v2 if f"__{arm}__" in k and "@" not in k]
    if ks:
        print(f"  {arm:16s} {v2[ks[0]]['releases'][0]['sigma_over_C']:.4f}")
caps = [v2[k]["releases"][-1]["sigma_over_C"] for k in v2 if "__capacity_public__" in k and "@" not in k and "_churn" not in k]
print(f"  capacity_public final sigma {min(caps):.3f}-{max(caps):.3f}")


def cell(d, arm, key="ema_test_accuracy", suffix="", tag=""):
    v = [last10(d[f"{s}{suffix}__{arm}__seed{i}{tag}"], key) for s in SPEEDS for i in SEEDS]
    return [f"{st.mean(v[j*5:(j+1)*5]):.2f}±{st.stdev(v[j*5:(j+1)*5]):.2f}" for j in range(3)]


def over(d, arm):
    eps = [d[f"severe__{arm}__seed{i}"]["per_client_reference_epsilon"] for i in SEEDS]
    frac = st.mean(100*sum(e > 10 + 1e-9 for e in x)/len(x) for x in eps)
    by = {s: st.mean(100*sum(e > 10 + 1e-9 for e in d[f"{s}__{arm}__seed{i}"]["per_client_reference_epsilon"])/1000 for i in SEEDS) for s in SPEEDS}
    return f"over(severe)={frac:.1f}% max={st.mean(max(x) for x in eps):.2f} by regime={', '.join(f'{v:.1f}' for v in by.values())}"


print("\nTable 3 (test) and Table 7 (validation)")
for label, d, arm, tag in (("non-private", noiseless, "noiseless", ""), ("population", v2, "unenforced_mean", ""),
                           ("local DP", v2, "local_dp", ""), ("PACE fixed", v2, "fixed40", ""),
                           ("PACE recal", v2, "capacity_public", ""), ("fixed 4/3", v2, "fixed40", "@43"),
                           ("recal 4/3", v2, "capacity_public", "@43"), ("no checks", v2, "unenforced_planned", ""),
                           ("checks pop", v2, "pace_mean", ""), ("count 28", v2, "fixed28", "")):
    if not all(f"{s}__{arm}__seed{i}{tag}" in d for s in SPEEDS for i in SEEDS):
        print(f"  {label:12s} incomplete"); continue
    extra = over(d, arm) if tag == "" and arm in ("unenforced_mean", "unenforced_planned", "local_dp", "fixed40") else ""
    print(f"  {label:12s} test {' '.join(cell(d, arm, tag=tag))}  val {' '.join(cell(d, arm, 'ema_accuracy', tag=tag))}  {extra}")


def paired(label, da, a, db, b, suffix="", ta="", tb="", deadline=False):
    out = []
    for s in SPEEDS:
        try:
            x = [last10(da[f"{s}{suffix}__{a}__seed{i}{ta}"], "ema_test_accuracy", deadline) -
                 last10(db[f"{s}{suffix}__{b}__seed{i}{tb}"], "ema_test_accuracy", deadline) for i in SEEDS]
        except KeyError:
            out.append(f"{s}: incomplete"); continue
        out.append(f"{s} {st.mean(x):+.2f}±{st.stdev(x):.2f} ({sum(v > 0 for v in x)}/5)")
    print(f"  {label:38s} " + " | ".join(out))


print("\nTable 4 and text (paired test differences from fixed40)")
paired("population - fixed", v2, "unenforced_mean", v2, "fixed40")
paired("population - recal", v2, "unenforced_mean", v2, "capacity_public")
paired("no checks - fixed", v2, "unenforced_planned", v2, "fixed40")
paired("checks@pop - fixed (deadline)", v2, "pace_mean", v2, "fixed40", deadline=True)
paired("count 28 - fixed", v2, "fixed28", v2, "fixed40")
paired("recal - fixed", v2, "capacity_public", v2, "fixed40")
paired("recal - count 28", v2, "capacity_public", v2, "fixed28")
paired("departures: count 28 - fixed", v2, "fixed28", v2, "fixed40", "_churn")
paired("departures: recal - fixed", v2, "capacity_public", v2, "fixed40", "_churn")
paired("departures: recal - count 28", v2, "capacity_public", v2, "fixed28", "_churn")
paired("4/3 fixed - fixed", v2, "fixed40", v2, "fixed40", ta="@43")
paired("4/3 recal - recal", v2, "capacity_public", v2, "capacity_public", ta="@43")
paired("4/3 recal - fixed", v2, "capacity_public", v2, "fixed40", ta="@43")
paired("10/7 fixed - fixed", v2, "fixed40", v2, "fixed40", ta="@107")
paired("10/7 recal - fixed", v2, "capacity_public", v2, "fixed40", ta="@107")
paired("q=1 - fixed", q1, "pace_reference", v2, "fixed40")
paired("recal deadline - fixed", v2, "capacity_public", v2, "fixed40", deadline=True)
paired("recal deadline - count 28", v2, "capacity_public", v2, "fixed28", deadline=True)

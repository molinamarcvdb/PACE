"""Summaries of the epsilon, q and n sweeps (scripts/runners/run_ablation_sweeps.py).

Per sweep point and arm: test accuracy of the EMA model over the last ten
releases (mean +- s.d. over seeds), the multiplier at the first and last
release, the releases completed, the fraction of clients over the cap and
the largest accounted epsilon. Usage:

  analyze_ablation_sweeps.py DIR [DIR ...] [--json OUT]

--json writes the per-point summaries for plot_ablation_sweeps.py.
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st
import sys

ARMS = ("noiseless", "population", "pace_fixed", "pace_recal")
SWEEPS = ("eps", "q", "n", "nK")


def load(directory):
    runs = {}
    for path in glob.glob(os.path.join(directory, "*__seed*.json")):
        payload = json.load(open(path))
        spec = payload["spec"]
        runs.setdefault((spec["sweep"], spec["value"], spec["arm"]), []).append(payload)
    return runs


def summary(payloads):
    acc = [100*st.mean(r["ema_test_accuracy"] for r in p["releases"][-10:]) for p in payloads]
    cap = payloads[0]["config"]["epsilon"]
    over = [100*sum(e > cap + 1e-9 for e in p["per_client_reference_epsilon"])/len(p["per_client_reference_epsilon"])
            for p in payloads]
    return dict(seeds=len(payloads), acc=st.mean(acc), sd=st.stdev(acc) if len(acc) > 1 else 0.,
                sigma0=st.mean(p["releases"][0]["sigma_over_C"] for p in payloads),
                sigma1=st.mean(p["releases"][-1]["sigma_over_C"] for p in payloads),
                releases=st.mean(len(p["releases"]) for p in payloads),
                over=st.mean(over), max_eps=max(max(p["per_client_reference_epsilon"]) for p in payloads),
                alpha=payloads[0]["config"]["alpha"])


def main():
    args = sys.argv[1:]
    out = None
    if "--json" in args:
        i = args.index("--json"); out = args[i+1]; del args[i:i+2]
    runs = {}
    for directory in args or ["results/ablations-20261112"]:
        runs.update(load(directory))
    if out:
        rows = [dict(sweep=s, value=v, arm=a, **summary(p)) for (s, v, a), p in sorted(runs.items())]
        json.dump(rows, open(out, "w"), indent=1)
    for sweep in SWEEPS:
        values = sorted({v for s, v, _ in runs if s == sweep})
        if not values:
            continue
        print(f"\n== {sweep} sweep")
        for value in values:
            for arm in ARMS:
                key = (sweep, value, arm)
                if key not in runs:
                    continue
                s = summary(runs[key])
                print(f"{sweep}={value:<6g} {arm:11s} n={s['seeds']} alpha={s['alpha']:<2d} "
                      f"acc {s['acc']:6.2f}±{s['sd']:.2f}  sigma {s['sigma0']:.3f}->{s['sigma1']:.3f}  "
                      f"releases {s['releases']:5.1f}  over {s['over']:5.1f}%  max eps {s['max_eps']:.2f}")


if __name__ == "__main__":
    main()

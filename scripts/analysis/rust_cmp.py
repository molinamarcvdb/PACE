"""Rust committee (accountant v2) against the matching simulated v2 runs."""
import json, statistics as st
import os
HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(HERE, "..", "..", "results", "emnist")
R = os.path.join(HERE, "..", "..", "results", "rust_in_the_loop")


def sim(q, sc, arm, seed):
    if q == "05":
        return f"{S}/v2-core-20261104/{sc}__fixed40__seed{seed}.json" if arm == "pace_reference" else f"{S}/v2-refbase-20261104/{sc}__pace_mean__seed{seed}.json"
    return f"{S}/v2-q1-20261104/{sc}__pace_reference__seed{seed}.json" if arm == "pace_reference" else f"{S}/v2-q1mean-20261104/{sc}__pace_mean__seed{seed}.json"


def last10(p, k):
    return 100*st.mean(r[k] for r in p["releases"][-10:])


# Completion times and sigma may differ in the last bit (macOS vs Linux libm,
# and the capacity runner's calibration path); everything else must be equal.
FLOATS = ("job_completion_times", "actual_sigma_over_C")


def strip(x):
    return {k: v for k, v in x.items() if k not in FLOATS}


def attempts_close(a, b):
    return len(a) == len(b) and all(
        len(x["job_completion_times"]) == len(y["job_completion_times"])
        and all(abs(u - v) < 1e-9 for u, v in zip(x["job_completion_times"], y["job_completion_times"]))
        and abs(x["actual_sigma_over_C"] - y["actual_sigma_over_C"]) < 1e-9
        and strip(x) == strip(y) for x, y in zip(a, b))


n = ok = 0; alld = []; cells = []; bad = []
for q in ("05", "1"):
    for arm in ("pace_reference", "pace_mean"):
        for sc in ("severe", "moderate", "equal"):
            d, dt = [], []
            for seed in range(14, 19):
                x = json.load(open(f"{R}/v2-rust-q{q}-20261104/{sc}__{arm}_rust__seed{seed}.json"))
                y = json.load(open(sim(q, sc, arm, seed)))
                assert abs(x["fixed_sigma_over_C"] - y["fixed_sigma_over_C"]) < 1e-9
                assert x["fixed_planned_charges"] == y["fixed_planned_charges"]
                same = (all(x[f] == y[f] for f in ("per_client_charges", "retired_at_stop", "successful_releases"))
                        and [r["time"] for r in x["releases"]] == [r["time"] for r in y["releases"]]
                        and [r["retired_count"] for r in x["releases"]] == [r["retired_count"] for r in y["releases"]]
                        and ("attempts" not in x or "attempts" not in y or attempts_close(x["attempts"], y["attempts"])))
                n += 1; ok += same
                if not same:
                    bad.append((q, arm, sc, seed))
                d.append(last10(x, "ema_accuracy") - last10(y, "ema_accuracy"))
                if "ema_test_accuracy" in x["releases"][0] and "ema_test_accuracy" in y["releases"][0]:
                    dt.append(last10(x, "ema_test_accuracy") - last10(y, "ema_test_accuracy"))
            alld += d; cells.append(st.mean(d))
            t = f"{st.mean(dt):+.2f}" if dt else "n/a"
            print(f"q{q} {arm:15s} {sc:8s} val {st.mean(d):+.2f}±{st.stdev(d):.2f} [{min(d):+.2f},{max(d):+.2f}] wins {sum(v > 0 for v in d)}/5  test {t}")
print("schedules identical", ok, "of", n, bad)
print(f"cell means {min(cells):+.2f}..{max(cells):+.2f}; per run {min(alld):+.2f}..{max(alld):+.2f}; overall mean {st.mean(alld):+.2f}")
x = json.load(open(f"{R}/v2-rust-q05-20261104/severe__pace_reference_rust__seed14.json"))
print("audit", {k: v for k, v in x["audit"].items() if not isinstance(v, (list, dict))})

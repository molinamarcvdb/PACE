"""Accountant-characterisation experiment, pooled across many seeds.
2024).

Pools canary cosines (grouped by latency tertile) and shadow cosines across
seeds before computing ROC/TPR, since a reliable TPR-at-low-FPR estimate
needs many more negative examples than a single seed's shadow set gives.

For each condition and latency group, reports three numbers: target
epsilon (what was configured), realized epsilon (what the accounting
mechanism itself reports as spent, i.e. the theoretical per-client cost),
and detected epsilon (the empirical estimate from the pooled canary vs
shadow cosines, via the same two-Gaussian estimator run_param_canary_audit
uses, just applied to the pooled data for a more robust estimate).

Saves a JSON compatible with an adapted version of plot_canary_roc.py,
keyed by condition instead of policy.
"""
import sys
sys.path.insert(0, "<repo>")
sys.path.insert(0, "<repo>/scripts/runners")

import json
import os
import numpy as np
from run_param_canary_audit import run_policy, _eps_from_two_gaussians

# Scale presets. Charges accrue per *buffered* round, so a client is charged
# T*K/n times over a campaign; that count is what determines both how hard
# the GDP shortcut fails (Table: overspend falls with charges) and whether
# the population exhausts its budget before the round budget runs out.
#
#   n1k  (headline): 100*200/1000 = 20 charges/client. Comparable to a real
#        cross-device deployment, where a device participates a handful of
#        times; the fast tail still retires but the population sustains
#        training, so there is no end-of-campaign collapse.
#   n200 (appendix): 200*80/200  = 80 charges/client. Every client is trained
#        to budget exhaustion. Retained deliberately as the exhaustion-regime
#        study, not as the headline operating point.
SCALES = {
    "n1k": dict(n_clients=1000, n_selected=100, n_rounds=100,
                buffer_size=200, n_canary_clients=200, min_eligible=50),
    "n200": dict(n_clients=200, n_selected=40, n_rounds=200,
                 buffer_size=80, n_canary_clients=60, min_eligible=20),
}
SCALE = os.environ.get("SCALE", "n1k")
if SCALE not in SCALES:
    raise SystemExit(f"SCALE must be one of {sorted(SCALES)}, got {SCALE!r}")
DATASET = os.environ.get("DATASET", "cifar10_pretrained")

COMMON = dict(
    dataset=DATASET,
    target_epsilon=10.0,
    target_delta=1e-5,
    latency_log_std=1.5,
    latency_dist="lognormal",
    n_shadow=5000,
    local_lr=0.01,
    local_epochs=1,
    server_lr=1.0,
    server_momentum=0.0,
    amplify_by_sampling=False,
    subsample_mode="poisson",
    # buffer_size K = 2k' at every scale, so q = 0.5 throughout and the
    # scales differ only in charges per client.
    #
    # min_eligible is the cohort floor of the samplable-anonymous-aggregation
    # step, set to k'/2. Once retirement drains the eligible set the remaining
    # rounds would release an essentially noise-only aggregate and destroy the
    # model; below this many charged clients the round is skipped entirely (no
    # update, no charge). Skipping is data-independent, so it costs no privacy.
    **SCALES[SCALE],
)

SEEDS = list(range(1, 9))

# (label, policy, use_rdp_safety, use_pld_safety, use_clt_gdp). The
# linear-GDP shortcut is intentionally absent: it is retained only as an
# analytical ablation. CLT-GDP and PLD are fixed-schedule comparisons; RDP
# is the certified accountant used for adaptive buffer-aware schedules.
CONDITIONS = [
    ("unsafe", "unsafe_fixed", False, False, False),
    ("clt_gdp", "fixed", False, False, True),
    ("rdp_certified", "fixed", True, False, False),
    ("pld_fixed", "fixed", False, True, False),
]

# Resume a single condition without recomputing the already pooled baselines.
# The final write below merges it into the existing JSON file.
ONLY_CONDITION = os.environ.get("ONLY_CONDITION")
if ONLY_CONDITION:
    CONDITIONS = [c for c in CONDITIONS if c[0] == ONLY_CONDITION]
    if not CONDITIONS:
        raise SystemExit(
            f"ONLY_CONDITION must be one of "
            f"{['unsafe', 'clt_gdp', 'rdp_certified', 'pld_fixed']}, "
            f"got {ONLY_CONDITION!r}"
        )

pooled = {}
for label, policy, use_rdp, use_pld, use_clt in CONDITIONS:
    slow, medium, fast, shadow_all = [], [], [], []
    canary_records, shadow_records = [], []
    pop_eps_list = []
    final_accuracy_per_seed = []
    realized_eps = {"slow": [], "medium": [], "fast": []}
    for seed in SEEDS:
        res = run_policy(
            seed=seed, policy=policy, use_rdp_safety=use_rdp,
            use_pld_safety=use_pld, use_clt_gdp=use_clt, **COMMON,
        )
        cids = res["canary_cids"]
        rates = np.array([res["latency_rates"][c] for c in cids])
        cosines = np.array(res["cosines"])
        theo_eps = np.array(res["theoretical_eps"])
        if len(rates) >= 6:
            r1, r2 = np.percentile(rates, [33, 66])
        else:
            r1 = r2 = float(rates.mean())
        participation = np.array(res["participation"], dtype=int)
        for cid, r, c, e, charges in zip(
                cids, rates, cosines, theo_eps, participation):
            gname = "slow" if r <= r1 else "medium" if r <= r2 else "fast"
            (slow if gname == "slow" else medium if gname == "medium" else fast).append(float(c))
            realized_eps[gname].append(float(e))
            canary_records.append({
                "seed": int(seed), "client_id": int(cid),
                "score": float(c), "charge_count": int(charges),
                "latency_rate": float(r), "theoretical_epsilon": float(e),
                "latency_group": gname,
            })
        shadow_all.extend([float(x) for x in res["shadow_cosines"]])
        shadow_records.extend(
            {"seed": int(seed), "score": float(x)}
            for x in res["shadow_cosines"]
        )
        acc = res.get("round_accuracies", [])
        final_accuracy_per_seed.append(
            float(np.mean(acc[-10:])) if acc else float("nan")
        )
        pop_eps_list.append(res["pop_empirical_eps"])
        print(f"  [{label}] seed={seed} done: pop_empirical_eps={res['pop_empirical_eps']:.3f}, "
              f"n_slow={len(slow)}, n_medium={len(medium)}, n_fast={len(fast)}, n_shadow={len(shadow_all)}")

    # Detected epsilon per group, from the *pooled* cosines/shadow (more
    # robust than averaging each seed's own small-sample estimate).
    shadow_arr = np.array(shadow_all)
    mu_null = float(shadow_arr.mean())
    sigma_null = float(shadow_arr.std() + 1e-12)
    detected_eps = {}
    group_arrays = {"slow": slow, "medium": medium, "fast": fast}
    for gname, vals in group_arrays.items():
        arr = np.array(vals)
        mu_g = float(arr.mean())
        sigma_g = float(arr.std(ddof=1) + 1e-12)
        detected_eps[gname] = _eps_from_two_gaussians(
            mu_g, sigma_g, sigma_null, COMMON["target_delta"])

    realized_mean = {g: float(np.mean(v)) if v else float("nan")
                      for g, v in realized_eps.items()}

    pooled[label] = {
        "slow": slow,
        "medium": medium,
        "fast": fast,
        "shadow_cosines": shadow_all,
        "canary_records": canary_records,
        "shadow_records": shadow_records,
        "pop_empirical_eps_per_seed": pop_eps_list,
        "pop_empirical_eps_mean": float(np.mean(pop_eps_list)),
        "final_accuracy_per_seed": final_accuracy_per_seed,
        "final_accuracy_mean": float(np.nanmean(final_accuracy_per_seed)),
        "final_accuracy_std": float(np.nanstd(final_accuracy_per_seed, ddof=1)),
        "target_epsilon": COMMON["target_epsilon"],
        "realized_epsilon": realized_mean,
        "detected_epsilon": detected_eps,
        "config": {k: v for k, v in COMMON.items()},
        "policy": policy,
        "seeds": SEEDS,
    }
    print(f"=> {label}: target={COMMON['target_epsilon']:.2f}  "
          f"realized(slow/med/fast)={realized_mean['slow']:.2f}/{realized_mean['medium']:.2f}/{realized_mean['fast']:.2f}  "
          f"detected(slow/med/fast)={detected_eps['slow']:.2f}/{detected_eps['medium']:.2f}/{detected_eps['fast']:.2f}  "
          f"pooled n_slow={len(slow)}, n_medium={len(medium)}, n_fast={len(fast)}, n_shadow={len(shadow_all)}\n")

_tag = f"{SCALE}_{DATASET}"
out_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", f"accountant_canary_pooled_eps10_{_tag}.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
if ONLY_CONDITION and os.path.exists(out_path):
    with open(out_path) as f:
        existing = json.load(f)
    existing.update(pooled)
    pooled = existing
with open(out_path, "w") as f:
    json.dump(pooled, f)
print(f"Saved pooled results to {out_path}")

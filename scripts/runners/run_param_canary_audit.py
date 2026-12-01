"""Parameter-space canary auditing for async user-level FL.

Implements Algorithm 2 of Andrew, Kairouz, Maddock et al. (ICLR 2024,
"One-shot Empirical Privacy Estimation for Federated Learning",
arXiv:2302.03098), adapted to async user-level FL with heterogeneous
participation.

Setup
-----
Designate K out of n clients as *canary clients*. For each canary
client i, draw c_i uniformly from S^{p-1} (unit sphere in the
model-parameter space, p = number of trainable parameters). When
canary client i is selected into a buffer, its local update is
replaced by PROJ(c_i; C) = c_i * C / ||c_i|| (the unit direction
scaled to the L2 clip norm). The rest of the pipeline (quantize,
DGauss noise, SecAgg, server update) is unchanged.

Test statistic
--------------
After T aggregations, for each canary client i compute
    g_i = <c_i, theta_T - theta_0> / ||theta_T - theta_0||,
the cosine angle between the canary direction and the model drift.

Null distribution
-----------------
For c uniformly sampled from S^{p-1} that was NOT used during
training, g ~ N(0, 1/p) at large p (Andrew et al., Prop. 3.2).
We additionally fit a parametric Gaussian to N_shadow shadow
canaries (drawn fresh, never injected) for an empirical null.

Per-group epsilon estimate
--------------------------
For each speed group (slow / medium / fast based on participation
count N_i), fit g ~ N(mu_g, sigma_g^2). Compare to N(0, 1/p) via
the Steinke (2022) PLD-based estimator. Report mu_g, sigma_g, and
hat_eps_g per group.

Why this is sharper than data-canary auditing
---------------------------------------------
The canary update is a unit vector in parameter space, not a data
sample whose gradient happens to point in some direction. It
bypasses the data -> loss -> gradient -> clip pipeline that
attenuates data-canary signal under heavy DP noise. The cosine
test has a known closed-form null and concentrates with sqrt(p),
giving a calibrated empirical privacy bound rather than a
correlation coefficient.

Defaults: cifar10_pretrained_mlp, n=1000, k=100, T=600, K=200
canary clients spread across speed tertiles.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm

from asyncddp.model import (
    MnistCNN, FemnistCNN, CifarCNN, PretrainedLinear, PretrainedMLP,
    PurchaseMLP, DistilBertLinear, count_params, get_model_params,
)
from asyncddp.simulator import FLConfig, run_simulation


# ---------------------------------------------------------------------------
# Dataset / model helpers
# ---------------------------------------------------------------------------

def _build_model(dataset: str, detected_nc: int | None = None) -> nn.Module:
    if dataset == "purchase":
        return PurchaseMLP(num_classes=100)
    if dataset == "cifar100_pretrained":
        return PretrainedLinear(num_classes=100)
    if dataset == "cifar10_pretrained":
        return PretrainedLinear(num_classes=10)
    if dataset == "cifar10_pretrained_mlp":
        return PretrainedMLP(num_classes=10)
    if dataset == "cifar10":
        return CifarCNN(num_classes=10)
    if dataset == "femnist":
        return FemnistCNN(num_classes=detected_nc or 62)
    if dataset == "agnews":
        return DistilBertLinear(num_classes=4)
    if dataset == "sst2":
        return DistilBertLinear(num_classes=2)
    if dataset == "dbpedia":
        return DistilBertLinear(num_classes=14)
    return MnistCNN()


# ---------------------------------------------------------------------------
# Canary directions
# ---------------------------------------------------------------------------

def make_canary_directions(
    canary_cids: list[int], n_params: int, rng: np.random.Generator,
) -> dict[int, torch.Tensor]:
    """One unit vector per canary client, drawn uniformly from S^{p-1}."""
    out = {}
    for cid in canary_cids:
        v = torch.from_numpy(rng.standard_normal(n_params).astype(np.float32))
        v /= v.norm().clamp_min(1e-12)
        out[cid] = v
    return out


def cosine_to_drift(c: torch.Tensor, drift: torch.Tensor) -> float:
    """g_i = <c_i, theta_T - theta_0> / ||theta_T - theta_0||."""
    drift_norm = drift.norm().clamp_min(1e-12)
    return float((c @ drift) / drift_norm)


def _trajectory_attack_scores(
    *,
    canary_dirs: dict[int, torch.Tensor],
    model_deltas: list[torch.Tensor],
    released_deltas: list[torch.Tensor],
    release_rounds: list[int],
    eligible_clients_per_release: list[list[int]],
    checkpoints: tuple[int, ...],
    n_shadow: int,
    n_params: int,
    seed: int,
) -> dict:
    """Scores for checkpoint and full-transcript server attacks.

    A checkpoint score is the signed cosine with cumulative model drift at a
    public round. The transcript score is Andrew et al.'s max-over-rounds
    signed cosine with the released aggregate delta. For the transcript null,
    random-direction projections are sampled jointly from their high-
    dimensional Gaussian limit with covariance equal to the Gram matrix of
    normalized released deltas divided by the parameter dimension. This
    preserves temporal correlation without a prohibitively large
    (n_shadow x n_params x n_rounds) multiplication.
    """
    if not model_deltas or not released_deltas:
        return {}
    if (len(model_deltas) != len(released_deltas)
            or len(model_deltas) != len(release_rounds)
            or len(model_deltas) != len(eligible_clients_per_release)):
        raise ValueError("recorded trajectory arrays have inconsistent lengths")

    cids = sorted(canary_dirs)
    canary_matrix = torch.stack([canary_dirs[c].cpu() for c in cids]).float()
    model = torch.stack([d.cpu().float() for d in model_deltas])
    released = torch.stack([d.cpu().float() for d in released_deltas])
    cumulative = torch.cumsum(model, dim=0)
    rng = np.random.default_rng(seed + 9191)

    checkpoint_scores: dict[str, dict] = {}
    round_array = np.asarray(release_rounds, dtype=int)
    for requested in checkpoints:
        valid = np.flatnonzero(round_array <= requested)
        if valid.size == 0:
            continue
        idx = int(valid[-1])
        vector = cumulative[idx]
        vector = vector / vector.norm().clamp_min(1e-12)
        observed = (canary_matrix @ vector).numpy()
        # For a random unseen direction and any fixed independent vector, the
        # cosine converges to N(0, 1/p); p is 5k--11k in these experiments.
        null = rng.normal(0.0, 1.0 / math.sqrt(n_params), size=n_shadow)
        checkpoint_scores[str(requested)] = {
            "actual_release_round": int(round_array[idx]),
            "canary_scores": observed.astype(float).tolist(),
            "shadow_scores": null.astype(float).tolist(),
        }

    norms = released.norm(dim=1, keepdim=True).clamp_min(1e-12)
    released_unit = released / norms
    observed_transcript = (canary_matrix @ released_unit.T).max(dim=1).values

    gram = (released_unit @ released_unit.T).double().numpy()
    gram = 0.5 * (gram + gram.T)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    transform = eigenvectors * np.sqrt(eigenvalues / n_params)[None, :]
    gaussian = rng.standard_normal((n_shadow, len(release_rounds)))
    null_trajectory = gaussian @ transform.T
    null_transcript = null_trajectory.max(axis=1)

    # System-specific transcript statistic. Eligibility E_t is public, while
    # the client's Poisson inclusion coin remains hidden. For each target,
    # sum released aggregates only over rounds in which it was eligible and
    # standardize by the exact random-direction null scale of that sum. This
    # accumulates repeated weak shifts instead of paying the multiple-testing
    # penalty of a max statistic. Under the high-dimensional random-direction
    # null, every standardized score is N(0,1), independent of the number and
    # correlation of eligible releases.
    eligible_sets = [set(cids_t) for cids_t in eligible_clients_per_release]
    matched_scores = []
    matched_has_exposure = []
    for row, cid in enumerate(cids):
        indices = [t for t, eligible in enumerate(eligible_sets) if cid in eligible]
        if not indices:
            matched_scores.append(0.0)
            matched_has_exposure.append(False)
            continue
        accumulated = released[indices].sum(dim=0)
        null_std = accumulated.norm().clamp_min(1e-12) / math.sqrt(n_params)
        matched_scores.append(float((canary_matrix[row] @ accumulated) / null_std))
        matched_has_exposure.append(True)
    matched_null = rng.standard_normal(n_shadow)

    return {
        "checkpoints": checkpoint_scores,
        "transcript": {
            "max_canary_scores": observed_transcript.numpy().astype(float).tolist(),
            "max_shadow_scores": null_transcript.astype(float).tolist(),
            "matched_canary_scores": matched_scores,
            "matched_has_exposure": matched_has_exposure,
            "matched_shadow_scores": matched_null.astype(float).tolist(),
            "n_releases": len(release_rounds),
            "first_release_round": int(release_rounds[0]),
            "last_release_round": int(release_rounds[-1]),
        },
        "null_model": (
            "checkpoint N(0,1/p); transcript joint Gaussian with "
            "release-direction Gram covariance G/p"
        ),
    }


# ---------------------------------------------------------------------------
# Andrew-style epsilon estimator
# ---------------------------------------------------------------------------

def _eps_from_two_gaussians(mu_obs: float, sigma_obs: float,
                            sigma_null: float, delta: float) -> float:
    """Empirical eps from comparing two Gaussian distributions of cosines:
    null  ~ N(0, sigma_null^2)
    obs   ~ N(mu_obs, sigma_obs^2)
    using Eq. (1) of Andrew et al. (a Kairouz et al. 2015 acceptance
    region for two Gaussians).

    For each threshold t we get a (FPR, FNR) point; we take the
    threshold that maximises the resulting eps estimate.
    """
    if sigma_obs <= 0 or sigma_null <= 0:
        return 0.0
    # Search over thresholds t. The interesting range covers both
    # distributions' tails.
    t_min = -6 * max(sigma_obs, sigma_null)
    t_max = mu_obs + 6 * max(sigma_obs, sigma_null)
    ts = np.linspace(t_min, t_max, 4001)
    eps_best = 0.0
    for t in ts:
        # Reject H0 if g > t.
        # FPR = Pr_null[g > t]
        # FNR = Pr_obs[g <= t]
        fpr = float(norm.sf(t / sigma_null))
        fnr = float(norm.cdf((t - mu_obs) / sigma_obs))
        # Symmetrise (also consider rejecting H0 if g <= t).
        for fp, fn in [(fpr, fnr), (1 - fpr, 1 - fnr)]:
            if fn > 1 - delta or fp > 1 - delta:
                continue
            if fp <= 1e-12 or fn <= 1e-12:
                continue
            v1 = math.log(max(1 - delta - fp, 1e-12) / max(fn, 1e-12))
            v2 = math.log(max(1 - delta - fn, 1e-12) / max(fp, 1e-12))
            eps = max(v1, v2)
            if eps > eps_best:
                eps_best = eps
    return eps_best


# ---------------------------------------------------------------------------
# Main per-policy run
# ---------------------------------------------------------------------------

def run_policy(
    *,
    dataset: str, policy: str,
    n_clients: int, n_selected: int, n_rounds: int,
    target_epsilon: float, latency_log_std: float, latency_dist: str,
    n_canary_clients: int,
    seed: int, local_lr: float, local_epochs: int,
    server_lr: float, server_momentum: float, amplify_by_sampling: bool,
    n_shadow: int, target_delta: float,
    buffer_size: int | None = None,
    subsample_mode: str = "poisson",
    use_rdp_safety: bool = False,
    use_pld_safety: bool = False,
    use_clt_gdp: bool = False,
    enforce_privacy_cap: bool | None = None,
    filter_cap: str | None = None,
    noise_overhead: float = 1.0,
    min_eligible: int | None = None,
    record_model_deltas: bool = False,
    trajectory_checkpoints: tuple[int, ...] = (10, 25, 50, 100),
) -> dict:

    # Buffered runs must all use the same hidden-Poisson aggregation path.
    # The unsafe baseline differs only in its spending/noise calibration; it
    # must not fall back to the legacy async path, which exposes a different
    # cohort and charges only selected clients.
    if policy == "unsafe_fixed" and buffer_size is None:
        mode = "async"
        spending = "fixed"
    else:
        mode = "distributed_adaptive"
        spending = policy

    # Build a model just to count parameters and capture theta_0.
    probe_model = _build_model(dataset)
    n_params = count_params(probe_model)
    theta_0 = get_model_params(probe_model).detach().clone()

    # Pick canary clients deterministically per seed.
    canary_rng = np.random.default_rng(seed + 4242)
    canary_cids = sorted(canary_rng.choice(
        n_clients, size=n_canary_clients, replace=False).tolist())
    canary_dirs = make_canary_directions(canary_cids, n_params, canary_rng)

    # Shadow directions: never injected, used to characterise the null.
    shadow_dirs = make_canary_directions(
        list(range(n_canary_clients, n_canary_clients + n_shadow)),
        n_params, np.random.default_rng(seed + 5151),
    )

    cfg = FLConfig(
        n_clients=n_clients, n_selected=n_selected, n_rounds=n_rounds,
        target_epsilon=target_epsilon, latency_log_std=latency_log_std,
        seed=seed, dataset=dataset, partition="iid", mode=mode,
        spending_policy=spending, retirement_threshold=0.05,
        local_lr=local_lr, local_epochs=local_epochs,
        server_lr=server_lr, server_momentum=server_momentum,
        amplify_by_sampling=amplify_by_sampling, latency_dist=latency_dist,
        target_delta=target_delta,
        buffer_size=buffer_size,
        subsample_mode=subsample_mode,
        use_rdp_safety=use_rdp_safety,
        use_pld_safety=use_pld_safety,
        use_clt_gdp=use_clt_gdp,
        enforce_privacy_cap=enforce_privacy_cap,
        filter_cap=filter_cap,
        min_eligible=min_eligible,
        noise_overhead=noise_overhead,
        record_model_deltas=record_model_deltas,
    )

    print(f"  Training {policy} ({n_canary_clients} canary clients of "
          f"{n_clients}; p={n_params}) ...")
    res = run_simulation(cfg, canary_directions=canary_dirs)

    # theta_T - theta_0 (the model drift over training)
    theta_T = res.final_model_params.detach()
    drift = theta_T - theta_0
    drift_norm = float(drift.norm())
    trajectory = (
        _trajectory_attack_scores(
            canary_dirs=canary_dirs,
            model_deltas=res.model_deltas,
            released_deltas=res.released_aggregate_deltas,
            release_rounds=res.model_delta_rounds,
            eligible_clients_per_release=res.participants_per_round,
            checkpoints=trajectory_checkpoints,
            n_shadow=n_shadow,
            n_params=n_params,
            seed=seed,
        )
        if record_model_deltas else {}
    )

    # Per-canary cosines
    cos_canary = {cid: cosine_to_drift(c, drift)
                  for cid, c in canary_dirs.items()}
    cos_shadow = np.array([cosine_to_drift(c, drift)
                           for c in shadow_dirs.values()])

    # Null statistics (empirical)
    mu_null = float(cos_shadow.mean())
    sigma_null = float(cos_shadow.std() + 1e-12)
    sigma_null_theory = 1.0 / math.sqrt(n_params)  # asymptotic

    # Per-canary metrics
    eps_dict = (res.adaptive_gdp_epsilon
                if res.adaptive_gdp_epsilon
                else res.per_client_epsilon)
    participation = list(res.per_client_participation)

    cids = sorted(cos_canary.keys())
    canary_cid_set = set(cids)
    parts = np.array([participation[c] for c in cids])
    cos_arr = np.array([cos_canary[c] for c in cids])
    eps_arr = np.array([eps_dict.get(c, 0.0) for c in cids])

    # Group analysis. Group by *latency rate* (a fixed property of each
    # client, set at simulation start) rather than by realized
    # participation. Policies that retire deterministically (e.g. Fixed)
    # compress the realized participation distribution to a near-spike at
    # the budget cap, which makes percentile-based grouping degenerate;
    # latency-rate grouping is policy-invariant so each canary client lands
    # in the same group across policies and the leakage comparison is
    # apples-to-apples.
    rates_full = (np.asarray(res.latency_rates)
                  if res.latency_rates is not None else None)
    if rates_full is not None and len(rates_full) >= n_clients:
        canary_rates = np.array([float(rates_full[c]) for c in cids])
        if len(canary_rates) >= 6:
            r1, r2 = np.percentile(canary_rates, [33, 66])
        else:
            r1 = r2 = float(canary_rates.mean())
        groups = {"slow": [], "medium": [], "fast": []}
        for c, r in zip(cids, canary_rates):
            groups["slow" if r <= r1 else "medium" if r <= r2 else "fast"
                   ].append(c)
    else:
        # Fallback: group by realized participation if rates unavailable.
        if len(cids) >= 6:
            t1, t2 = np.percentile(parts, [33, 66])
        else:
            t1 = t2 = parts.mean()
        groups = {"slow": [], "medium": [], "fast": []}
        for c, p in zip(cids, parts):
            groups["slow" if p <= t1 else "medium" if p <= t2 else "fast"
                   ].append(c)

    group_stats = {}
    for gname, gcids in groups.items():
        if len(gcids) < 2:
            group_stats[gname] = None
            continue
        gcos = np.array([cos_canary[c] for c in gcids])
        mu_g = float(gcos.mean())
        sigma_g = float(gcos.std(ddof=1) + 1e-12)
        eps_hat = _eps_from_two_gaussians(
            mu_g, sigma_g, sigma_null, target_delta)
        group_stats[gname] = {
            "n": len(gcids),
            "mean_participation": float(np.mean([participation[c] for c in gcids])),
            "mean_theoretical_eps": float(np.mean([eps_dict.get(c, 0.0) for c in gcids])),
            "cosine_mean": mu_g,
            "cosine_std": sigma_g,
            "z_vs_null": (mu_g - mu_null) / sigma_null,
            "empirical_eps": eps_hat,
        }

    # Population-level
    mu_obs = float(cos_arr.mean())
    sigma_obs = float(cos_arr.std(ddof=1) + 1e-12)
    eps_population = _eps_from_two_gaussians(
        mu_obs, sigma_obs, sigma_null, target_delta)

    print(f"    p={n_params}  ||theta_T-theta_0||={drift_norm:.4f}")
    print(f"    null: mean={mu_null:+.6f}  std={sigma_null:.6f}  "
          f"(theory {sigma_null_theory:.6f})  shadow={n_shadow}")
    print(f"    pop:  mean={mu_obs:+.6f}  std={sigma_obs:.6f}  "
          f"hat_eps={eps_population:.2f}  (target={target_epsilon})")
    for gname in ("slow", "medium", "fast"):
        s = group_stats[gname]
        if s is None:
            continue
        print(f"      {gname:6s}: n={s['n']:4d}  T_i={s['mean_participation']:6.1f}  "
              f"theo_eps={s['mean_theoretical_eps']:6.2f}  "
              f"cos={s['cosine_mean']:+.5f}  z={s['z_vs_null']:+.2f}  "
              f"hat_eps={s['empirical_eps']:.2f}")

    return {
        "policy": policy,
        "accountant_mode": (
            "pld" if use_pld_safety else
            "rdp" if use_rdp_safety else
            "clt_gdp" if use_clt_gdp else "legacy_gdp"
        ),
        "enforce_privacy_cap": (
            policy != "unsafe_fixed"
            if enforce_privacy_cap is None else bool(enforce_privacy_cap)
        ),
        "filter_cap": filter_cap,
        "target_epsilon": float(target_epsilon),
        "target_delta": float(target_delta),
        "subsampling_rate": (
            float(n_selected / buffer_size) if buffer_size else 1.0
        ),
        "noise_multiplier": (
            float((n_selected / buffer_size) /
                  math.sqrt(next(x for x in res.per_round_mu_sq if x > 0)))
            if buffer_size and any(x > 0 for x in res.per_round_mu_sq)
            else None
        ),
        "n_params": int(n_params),
        "drift_norm": drift_norm,
        "canary_cids": [int(c) for c in cids],
        "participation": parts.tolist(),
        "contributions": [int(res.per_client_contributions[c]) for c in cids],
        "theoretical_eps": eps_arr.tolist(),
        "cosines": cos_arr.tolist(),
        "shadow_cosines": cos_shadow.tolist(),
        "null_mean": mu_null,
        "null_std": sigma_null,
        "null_std_theory": sigma_null_theory,
        "pop_cosine_mean": mu_obs,
        "pop_cosine_std": sigma_obs,
        "pop_empirical_eps": eps_population,
        "group_stats": group_stats,
        "round_accuracies": list(res.round_accuracies),
        "per_round_time": list(res.per_round_time or []),
        "per_round_active_size": list(getattr(res, "per_round_active_size", None) or []),
        "per_round_retired_count": list(getattr(res, "per_round_retired_count", None) or []),
        # Exact, privacy-relevant trace for every successful release.  Store
        # only canary IDs: this is sufficient to reconstruct each plotted
        # canary's charged-release history without serialising every client's
        # eligibility bit.
        "eligible_canaries_per_release": [
            [int(cid) for cid in eligible if cid in canary_cid_set]
            for eligible in res.participants_per_round
        ],
        "latency_rates": (res.latency_rates.tolist()
                          if res.latency_rates is not None else []),
        "trajectory_attack": trajectory,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot(all_results: dict[str, dict], dataset: str, seed: int,
          out_path: str) -> None:
    policies = list(all_results.keys())
    n = len(policies)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]
    eps_min = min(min(r["theoretical_eps"]) for r in all_results.values())
    eps_max = max(max(r["theoretical_eps"]) for r in all_results.values())

    for ax, pol in zip(axes, policies):
        r = all_results[pol]
        sc = ax.scatter(r["participation"], r["cosines"], c=r["theoretical_eps"],
                        cmap="RdYlBu_r", vmin=eps_min, vmax=eps_max,
                        edgecolor="k", linewidth=0.4, s=45, alpha=0.85,
                        zorder=3)
        if len(r["participation"]) > 1:
            z = np.polyfit(r["participation"], r["cosines"], 1)
            xfit = np.linspace(min(r["participation"]),
                                max(r["participation"]), 100)
            ax.plot(xfit, np.polyval(z, xfit), "k--", lw=1.5, alpha=0.5,
                    zorder=2)
        ax.axhline(0, color="grey", lw=0.6, alpha=0.5, zorder=1)

        label = {"unsafe_fixed": "Unsafe (naive)",
                 "fixed": "Fixed (retire)",
                 "retire_median": "RetireMedian",
                 "retire_harmonic": "RetireHarmonic"}.get(pol, pol)
        title = (f"{label}\n"
                 f"pop $\\hat\\varepsilon$={r['pop_empirical_eps']:.2f}, "
                 f"||$\\Delta\\theta$||={r['drift_norm']:.2f}")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Participation count $T_i$", fontsize=9)
        if ax == axes[0]:
            ax.set_ylabel(r"Canary-direction cosine $g_i$", fontsize=9)
        ax.grid(True, alpha=0.12, zorder=0)
        ax.tick_params(labelsize=8)

    cbar = fig.colorbar(sc, ax=axes, location="right", shrink=0.85,
                        pad=0.02, aspect=25)
    cbar.set_label(r"True theoretical $\varepsilon_i$", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    fig.suptitle(f"Parameter-space canary audit (Andrew et al. 2023) — "
                 f"{dataset}, seed={seed}", fontsize=11)
    fig.subplots_adjust(top=0.83, wspace=0.08)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10_pretrained_mlp",
                   choices=["cifar10_pretrained_mlp", "cifar10_pretrained",
                            "cifar100_pretrained", "agnews", "sst2",
                            "purchase", "cifar10", "mnist", "femnist"])
    p.add_argument("--n-clients", type=int, default=1000)
    p.add_argument("--n-selected", type=int, default=100)
    p.add_argument("--n-rounds", type=int, default=600)
    p.add_argument("--target-epsilon", type=float, default=100.0)
    p.add_argument("--target-delta", type=float, default=1e-5)
    p.add_argument("--latency-log-std", type=float, default=1.5)
    p.add_argument("--latency-dist", default="trimodal",
                   choices=["lognormal", "truncnormal", "mixture", "trimodal"])
    p.add_argument("--n-canary-clients", type=int, default=200,
                   help="Number of clients designated as canaries. Their "
                        "training updates are replaced with PROJ(c_i; C). "
                        "200 of n=1000 gives ~tertile-sized groups for the "
                        "fast/medium/slow comparison.")
    p.add_argument("--n-shadow", type=int, default=2000,
                   help="Number of unobserved canary directions used to "
                        "characterise the null distribution N(0, 1/p) "
                        "empirically.")
    p.add_argument("--policies", nargs="+",
                   default=["unsafe_fixed", "fixed", "retire_median"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--local-lr", type=float, default=0.01)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--server-lr", type=float, default=1.0)
    p.add_argument("--server-momentum", type=float, default=0.0,
                   help="0.9 = standard DP-FL recipe (Kairouz 2021).")
    p.add_argument("--amplify-by-sampling", action="store_true")
    p.add_argument("--buffer-size", type=int, default=None,
                   help="Committee buffer-then-subsample: K clients form "
                        "the buffer, k'=n_selected of them are aggregated. "
                        "Yields rigorous q=k'/K amplification at the "
                        "buffer→aggregate step. Mutually exclusive with "
                        "--amplify-by-sampling.")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    base = (f"param_canary_{args.dataset}_s{args.seed}_n{args.n_clients}"
            f"_K{args.n_canary_clients}_sl{args.latency_log_std}"
            f"_{args.latency_dist}{suffix}")

    print("=" * 72)
    print(f"Parameter-space canary audit on {args.dataset}")
    print(f"  n={args.n_clients}, k={args.n_selected}, T={args.n_rounds}, "
          f"K_canary={args.n_canary_clients}")
    print(f"  eps_target={args.target_epsilon}, delta={args.target_delta}")
    print(f"  sigma_lat={args.latency_log_std} ({args.latency_dist})")
    print(f"  shadow canaries: {args.n_shadow}")
    print(f"  policies: {args.policies}")
    print("=" * 72)

    all_results = {}
    for pol in args.policies:
        print(f"\n--- {pol} ---")
        all_results[pol] = run_policy(
            dataset=args.dataset, policy=pol,
            n_clients=args.n_clients, n_selected=args.n_selected,
            n_rounds=args.n_rounds, target_epsilon=args.target_epsilon,
            latency_log_std=args.latency_log_std,
            latency_dist=args.latency_dist,
            n_canary_clients=args.n_canary_clients,
            seed=args.seed, local_lr=args.local_lr,
            local_epochs=args.local_epochs,
            server_lr=args.server_lr,
            server_momentum=args.server_momentum,
            amplify_by_sampling=args.amplify_by_sampling,
            n_shadow=args.n_shadow,
            target_delta=args.target_delta,
            buffer_size=args.buffer_size,
        )

    fig_path = f"figures/{base}.png"
    _plot(all_results, args.dataset, args.seed, fig_path)
    res_path = f"results/{base}.json"
    with open(res_path, "w") as f:
        json.dump({"config": vars(args), "results": all_results}, f, indent=2)
    print(f"Saved {res_path}")


if __name__ == "__main__":
    main()

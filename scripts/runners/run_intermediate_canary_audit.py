#!/usr/bin/env python3
"""Run checkpoint and full-transcript parameter-canary attacks.

The training configuration matches the accountant-characterisation runs. In
addition to the final model, the simulator records each successful aggregate
release. We score fixed public checkpoints and Andrew et al.'s max-over-round
transcript statistic, then save per-canary records for holdout processing.

Environment variables:
  DATASET=cifar10_pretrained|dbpedia
  SCALE=n1k|n200
  ONLY_CONDITION=unsafe|pld_population|clt_gdp|rdp_certified|pld_fixed|rdp_filter_v2
  SEEDS=1,2,...,8
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_param_canary_audit import run_policy  # noqa: E402


SCALES = {
    "n1k": dict(
        n_clients=1000, n_selected=100, n_rounds=100,
        buffer_size=200, n_canary_clients=200, min_eligible=50,
    ),
    "n200": dict(
        n_clients=200, n_selected=40, n_rounds=200,
        buffer_size=80, n_canary_clients=60, min_eligible=20,
    ),
}
CONDITIONS = (
    ("unsafe", "unsafe_fixed", False, False, False, False),
    # Controlled baseline: identical PLD calibration to pld_fixed, but the
    # per-client cap is not enforced.
    ("pld_population", "fixed", False, True, False, False),
    ("clt_gdp", "fixed", False, False, True, True),
    ("rdp_certified", "fixed", True, False, False, True),
    ("pld_fixed", "fixed", False, True, False, True),
    # Same PLD calibration and sigma as pld_population, enforced by the paper's
    # fixed-order RDP filter (Theorem 6, accountant v2); PLD still reports epsilon.
    ("rdp_filter_v2", "fixed", False, True, False, True),
)
FILTER_CAPS = {"rdp_filter_v2": "rdp_v2"}
CHECKPOINTS = (10, 25, 50, 100)


def main() -> None:
    dataset = os.environ.get("DATASET", "cifar10_pretrained")
    scale = os.environ.get("SCALE", "n1k")
    if scale not in SCALES:
        raise SystemExit(f"unknown SCALE={scale!r}")
    only = os.environ.get("ONLY_CONDITION")
    conditions = [c for c in CONDITIONS if only is None or c[0] == only]
    if not conditions:
        raise SystemExit(f"unknown ONLY_CONDITION={only!r}")
    seeds = [int(x) for x in os.environ.get("SEEDS", "1,2,3,4,5,6,7,8").split(",")]

    common = dict(
        dataset=dataset,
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
        record_model_deltas=True,
        trajectory_checkpoints=CHECKPOINTS,
        **SCALES[scale],
    )

    output_path = ROOT / "results" / f"intermediate_canary_eps10_{scale}_{dataset}.json"
    if output_path.exists():
        output = json.loads(output_path.read_text())
    else:
        output = {}

    for label, policy, use_rdp, use_pld, use_clt, enforce_cap in conditions:
        accountant_mode = (
            "pld" if use_pld else "rdp" if use_rdp else
            "clt_gdp" if use_clt else "legacy_gdp"
        )
        previous = output.get(label, {})
        reusable = (
            previous.get("accountant_mode") == accountant_mode
            and previous.get("enforce_privacy_cap") == enforce_cap
            and previous.get("filter_cap") == FILTER_CAPS.get(label)
        )
        completed_seeds = list(previous.get("seeds", [])) if reusable else []
        canary_records = list(previous.get("canary_records", [])) if reusable else []
        checkpoint_shadow_records = (
            list(previous.get("checkpoint_shadow_records", [])) if reusable else []
        )
        transcript_max_shadow_records = (
            list(previous.get("transcript_max_shadow_records", [])) if reusable else []
        )
        transcript_matched_shadow_records = (
            list(previous.get("transcript_matched_shadow_records", [])) if reusable else []
        )
        final_accuracy_per_seed = (
            list(previous.get("final_accuracy_per_seed", [])) if reusable else []
        )
        noise_multiplier_per_seed = (
            list(previous.get("noise_multiplier_per_seed", [])) if reusable else []
        )

        def checkpoint() -> None:
            output[label] = {
                "config": {
                    key: value for key, value in common.items()
                    if key not in {"record_model_deltas", "trajectory_checkpoints"}
                },
                "checkpoints": list(CHECKPOINTS),
                "seeds": completed_seeds,
                "policy": policy,
                "accountant_mode": accountant_mode,
                "enforce_privacy_cap": enforce_cap,
                "filter_cap": FILTER_CAPS.get(label),
                "noise_multiplier_per_seed": noise_multiplier_per_seed,
                "canary_records": canary_records,
                "checkpoint_shadow_records": checkpoint_shadow_records,
                "transcript_max_shadow_records": transcript_max_shadow_records,
                "transcript_matched_shadow_records": transcript_matched_shadow_records,
                "final_accuracy_per_seed": final_accuracy_per_seed,
                "trajectory_null_model": (
                    "checkpoint N(0,1/p); transcript joint Gaussian with "
                    "release-direction Gram covariance G/p"
                ),
            }
            output_path.write_text(json.dumps(output) + "\n")

        for seed in seeds:
            if seed in completed_seeds:
                print(f"[{dataset}/{label}] seed={seed} already complete; skipping")
                continue
            res = run_policy(
                seed=seed,
                policy=policy,
                use_rdp_safety=use_rdp,
                use_pld_safety=use_pld,
                use_clt_gdp=use_clt,
                enforce_privacy_cap=enforce_cap,
                filter_cap=FILTER_CAPS.get(label),
                **common,
            )
            cids = res["canary_cids"]
            rates = np.asarray([res["latency_rates"][c] for c in cids])
            r1, r2 = np.percentile(rates, [33, 66])
            trajectory = res["trajectory_attack"]
            checkpoints = trajectory["checkpoints"]
            transcript_max_scores = trajectory["transcript"]["max_canary_scores"]
            transcript_matched_scores = trajectory["transcript"]["matched_canary_scores"]
            transcript_has_exposure = trajectory["transcript"]["matched_has_exposure"]

            for j, cid in enumerate(cids):
                rate = float(rates[j])
                group = "slow" if rate <= r1 else "medium" if rate <= r2 else "fast"
                canary_records.append({
                    "seed": seed,
                    "client_id": int(cid),
                    "latency_rate": rate,
                    "latency_group": group,
                    "charge_count": int(res["participation"][j]),
                    "contribution_count": int(res["contributions"][j]),
                    "final_score": float(res["cosines"][j]),
                    "transcript_max_score": float(transcript_max_scores[j]),
                    "transcript_matched_score": float(transcript_matched_scores[j]),
                    "transcript_has_exposure": bool(transcript_has_exposure[j]),
                    "checkpoint_scores": {
                        round_key: float(cell["canary_scores"][j])
                        for round_key, cell in checkpoints.items()
                    },
                })

            for round_key, cell in checkpoints.items():
                checkpoint_shadow_records.extend(
                    {
                        "seed": seed,
                        "round": int(round_key),
                        "actual_release_round": int(cell["actual_release_round"]),
                        "score": float(score),
                    }
                    for score in cell["shadow_scores"]
                )
            transcript_max_shadow_records.extend(
                {"seed": seed, "score": float(score)}
                for score in trajectory["transcript"]["max_shadow_scores"]
            )
            transcript_matched_shadow_records.extend(
                {"seed": seed, "score": float(score)}
                for score in trajectory["transcript"]["matched_shadow_scores"]
            )
            acc = res.get("round_accuracies", [])
            final_accuracy_per_seed.append(
                float(np.mean(acc[-10:])) if acc else float("nan")
            )
            noise_multiplier_per_seed.append(res["noise_multiplier"])
            completed_seeds.append(seed)
            checkpoint()
            print(
                f"[{dataset}/{label}] seed={seed} complete: "
                f"releases={trajectory['transcript']['n_releases']}, "
                f"fast mean matched-z="
                f"{np.mean([transcript_matched_scores[j] for j, r in enumerate(rates) if r > r2]):.3f}"
            )

        checkpoint()
        print(f"Saved {label} to {output_path}")


if __name__ == "__main__":
    main()

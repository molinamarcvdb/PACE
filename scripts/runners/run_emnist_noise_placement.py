"""One matched EMNIST seed: committee versus preannounced fixed-K client shares.

The committee release/ledger gate is retained in both arms. This isolates
noise placement with honest training clients; it is neither local DP nor a
standalone implementation of a client-noise cryptographic protocol.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from run_federated_emnist_pilot import ROOT, run_one, tag
from run_g3_study import _atomic_json
from asyncddp.noise import parallel_exact_noise

METHODS = ("committee", "client_fixed_k")


def compare(committee: dict, clients: dict) -> dict:
    if (committee["method"], clients["method"]) != METHODS:
        raise ValueError("expected committee and client_fixed_k results")
    for field in ("source_sha256", "data_sha256", "writer_split_sha256", "trace_sha256",
                  "initial_model_sha256", "partition_sha256", "model_dimension", "attempts_requested"):
        if committee[field] != clients[field]:
            raise ValueError(f"unmatched noise-placement inputs: {field}")
    if set(committee["config"]) != set(clients["config"]):
        raise ValueError("configuration schema differs")
    for key, value in committee["config"].items():
        if key != "noise_share_source" and value != clients["config"][key]:
            raise ValueError(f"unmatched noise-placement configuration: {key}")
    cfg = committee["config"]
    noise_model = committee.get("noise_model", "exact_discrete")
    if noise_model not in ("exact_discrete", "gaussian_reference") or noise_model != clients.get(
            "noise_model", "exact_discrete"):
        raise ValueError("noise models differ or are unsupported")
    equal_noise_control = committee.get("equal_noise_control", False)
    if equal_noise_control != clients.get("equal_noise_control", False):
        raise ValueError("noise-placement control modes differ")
    if equal_noise_control and (
        noise_model != "gaussian_reference" or not cfg["record_model_deltas"]
        or cfg["honest_live_floor"] != cfg["live_privatisers"]
    ):
        raise ValueError("equal-noise control requires recorded all-honest Gaussian reference")
    for arm in (committee, clients):
        maximum = (arm["max_accounted_epsilon"] if noise_model == "exact_discrete" else
                   arm["reference_schedule_max_epsilon"])
        if (arm["dp_claim"] != (noise_model == "exact_discrete")
                or cfg["experimental_gaussian_reference"] != (noise_model == "gaussian_reference")
                or maximum is None or not math.isfinite(maximum)
                or maximum > cfg["target_epsilon"] + 1e-6
                or cfg["min_eligible"] != cfg["buffer_size"]
                or any(len(cohort) != cfg["buffer_size"]
                       for cohort in arm["charged_clients_per_release"])):
            raise ValueError("invalid privacy cap or full-buffer condition")
    schedule_fields = ("release_attempt_indices", "charged_clients_per_release",
                       "contributors_per_release", "retired_clients_per_release",
                       "upload_ids_per_release", "source_model_versions_per_release",
                       "simulated_release_times")
    equal_schedule = all(committee[field] == clients[field] for field in schedule_fields)
    rows = []
    for arm in (committee, clients):
        rows.append({key: arm[key] for key in (
            "method", "mean_validation_accuracy_last_10", "final_validation_accuracy",
            "successful_releases", "runtime_seconds", "max_accounted_epsilon")} | {
                "max_client_charges": max(arm["per_client_charges"], default=0),
                "sum_noise_reference_scale_over_C": arm["noise_scale_over_C_per_release"][0],
                "honest_noise_floor": cfg["honest_live_floor"] if arm["method"] == "committee" else cfg["buffer_size"],
                "live_noise_contributors": cfg["live_privatisers"] if arm["method"] == "committee" else cfg["buffer_size"],
                "reference_schedule_max_epsilon": arm.get(
                    "reference_schedule_max_epsilon", arm["max_accounted_epsilon"]),
                "dp_claim": arm["dp_claim"],
            })
    report = {
        "status": ("equal_noise_reference_control" if equal_noise_control else
                   "exploratory_single_seed_noise_placement_comparison"),
        "noise_model": noise_model,
        "equal_noise_control": equal_noise_control,
        "sampler_scope": ("exact discrete shares" if noise_model == "exact_discrete" else
                          "continuous Gaussian-reference utility surrogate, not discrete protocol certification"),
        "common_random_numbers": noise_model == "gaussian_reference",
        "seed": cfg["seed"], "rows": rows,
        "identical_realised_schedules": equal_schedule,
        "noise_only_interpretation_allowed": equal_schedule,
        "committee_minus_client_accuracy_pp": 100 * (
            committee["mean_validation_accuracy_last_10"] - clients["mean_validation_accuracy_last_10"]),
        "training_clients": "all honest; every eligible upload adds a share, including hidden zeros",
        "scope": "fixed-policy noise-placement ablation with the same committee ledger gate in both arms",
        "runtime_scope": "functional Python simulation, not deployment or cryptographic latency",
        "test_images_accessed": False,
    }
    if equal_noise_control:
        for arm in (committee, clients):
            releases = arm["successful_releases"]
            if releases < 1 or any(len(arm[field]) != releases for field in (
                "noise_scale_over_C_per_release", "release_aggregate_sha256",
                "validation_accuracy_per_release", "validation_balanced_accuracy_per_release",
            )) or not arm["final_model_sha256"]:
                raise ValueError("equal-noise control is missing per-release/model evidence")
        fields = {
            "identical_noise_scales": "noise_scale_over_C_per_release",
            "identical_released_aggregates": "release_aggregate_sha256",
            "identical_learning_curves": "validation_accuracy_per_release",
            "identical_balanced_accuracy_curves": "validation_balanced_accuracy_per_release",
            "identical_loss_curves": "validation_loss_per_attempt",
            "identical_final_models": "final_model_sha256",
            "identical_charge_counts": "per_client_charges",
        }
        report.update({check: committee[field] == clients[field] for check, field in fields.items()})
        report["equal_noise_control_passed"] = equal_schedule and all(report[check] for check in fields)
        report["scope"] = (
            "all-honest equal-variance Gaussian-reference implementation control; "
            "common aggregate draws, not an independent per-party sampler or cryptographic test")
        report["committee_corruption_tolerance_in_control"] = 0
    return report


def child(args, method: str) -> dict:
    identity = tag(method, args.local_lr, args.clip_norm, args.seed, args.attempts) + "__fullK"
    if args.noise_model != "exact_discrete":
        identity += "__" + args.noise_model
    if args.equal_noise_control:
        identity += "__equal_noise"
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--method", method,
               "--local-lr", str(args.local_lr), "--clip-norm", str(args.clip_norm),
               "--seed", str(args.seed), "--attempts", str(args.attempts),
               "--noise-workers", str(args.noise_workers),
               "--noise-model", args.noise_model,
               "--data-dir", str(args.data_dir), "--output-dir", str(args.output_dir)]
    if args.equal_noise_control:
        command.append("--equal-noise-control")
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0")
    print(f"LAUNCH {identity}", flush=True)
    with (args.output_dir / f"{identity}.log").open("a") as log:
        completed = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"{identity} failed; see its log")
    return json.loads((args.output_dir / f"{identity}.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--pair", action="store_true")
    selection.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=100)
    parser.add_argument("--noise-workers", type=int, default=6,
                        help="CPU workers per arm for exact coordinate draws, not simulated parties")
    parser.add_argument("--noise-model", choices=("exact_discrete", "gaussian_reference"),
                        default="exact_discrete", help="fast reference mode is an accuracy-only surrogate")
    parser.add_argument("--equal-noise-control", action="store_true",
                        help="all 8 privatisers honest; compare equal aggregate variance in reference mode")
    parser.add_argument("--local-lr", type=float, choices=(0.05, 0.2), default=0.2)
    parser.add_argument("--clip-norm", type=float, choices=(0.1, 0.5), default=0.1)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "federated_emnist")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "emnist_noise_placement")
    args = parser.parse_args()
    if args.seed < 0 or not 1 <= args.attempts <= 100 or not 1 <= args.noise_workers <= 12:
        parser.error("seed must be nonnegative, attempts 1..100, noise workers 1..12")
    if args.equal_noise_control and args.noise_model != "gaussian_reference":
        parser.error("--equal-noise-control requires --noise-model gaussian_reference")
    args.data_dir, args.output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.umask(0o077)
    if args.pair:
        _atomic_json(args.output_dir / "comparison_protocol.json", {
            "seed": args.seed, "n_clients": 1000, "K": 200, "q": 0.5,
            "calibration_horizon": 100, "attempts": args.attempts,
            "planned_charges_per_client": 20, "epsilon": 10, "delta": 1e-5,
            "local_lr": args.local_lr, "clip_norm": args.clip_norm,
            "sampling_workers_per_arm": args.noise_workers,
            "noise_model": args.noise_model,
            "equal_noise_control": args.equal_noise_control,
            "common_random_numbers": args.noise_model == "gaussian_reference",
            "buffering_mode": "in_flight", "full_buffers_only": True,
            "committee": {"live": 8, "honest_floor": 8 if args.equal_noise_control else 6},
            "client_fixed_k": {"honest_floor": 200, "scale_chosen_before_jobs": True},
            "scope": __doc__, "test_images_accessed": False,
        })
        with ThreadPoolExecutor(max_workers=2) as executor:
            arms = list(executor.map(lambda method: child(args, method), METHODS))
        report = compare(*arms)
        _atomic_json(args.output_dir / "comparison_summary.json", report)
        print(json.dumps(report, indent=2), flush=True)
        if args.equal_noise_control and not report["equal_noise_control_passed"]:
            raise RuntimeError("equal-noise control differs; inspect the saved comparison summary")
    else:
        with parallel_exact_noise(args.noise_workers if args.noise_model == "exact_discrete" else 1):
            run_one(SimpleNamespace(**vars(args), buffering_mode="in_flight", full_buffers=True))


if __name__ == "__main__":
    main()

"""EMNIST-62 writer-disjoint validation pilot, with exact integer-space noise.

Four curator settings select one shared configuration; PACE and a clipped,
quantised noiseless control then use it. No test-writer images are accessed.
This is exploratory tuning, not a multi-seed publication result or crypto benchmark.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from asyncddp.federated_emnist import FILES, file_hash, load_pilot, prepare_data, split_writers, writer_ids
from asyncddp.simulator import FLConfig, make_simulation_trace, run_simulation
from run_g3_study import _atomic_json, _source_fingerprint

GRID = tuple((lr, clip) for lr in (0.05, 0.2) for clip in (0.1, 0.5))
METHODS = ("trusted_curator", "committee", "noiseless_control", "client_fixed_k")
PROTOCOL = {
    "version": 2, "task": "TFF federated EMNIST-62", "train_writers": 1000,
    "validation_writers": 200, "writer_split_seed": 20261009,
    "horizon": 100, "buffer": 200, "poisson_q": 0.5,
    "epsilon": 10, "delta": 1e-5, "local_epochs": 1, "batch_size": 32,
    "server_lr": 1, "server_momentum": 0.9,
    "grid": GRID, "selection": "curator mean validation accuracy over last 10 successful releases",
    "test_policy": "test-writer images remain untouched throughout this pilot",
    "baseline": "clipped, quantised noiseless control on the curator reference retirement schedule; no DP",
    "scope": "functional utility simulation, no encryption/proofs/communication timings",
    "tuning_privacy": "exploratory public benchmark validation; not an accounted private tuning release",
    "buffering_mode": "in_flight",
    "asynchrony": "one outstanding job per client; fetched models and completion times persist across releases; completed clients fetch again after buffer processing",
}


def protocol_for(buffering_mode: str) -> dict:
    return PROTOCOL | {
        "buffering_mode": buffering_mode,
        "asynchrony": (PROTOCOL["asynchrony"] if buffering_mode == "in_flight" else
                       "legacy per-round arrival ranking with fresh current-model updates"),
    }


def make_config(method: str, lr: float, clip: float, seed: int = 1,
                buffering_mode: str = "in_flight", *, full_buffers: bool = False,
                noise_model: str = "exact_discrete", equal_noise_control: bool = False) -> FLConfig:
    if method not in METHODS or (lr, clip) not in GRID:
        raise ValueError("method or hyperparameters outside the pilot protocol")
    if noise_model not in ("exact_discrete", "gaussian_reference"):
        raise ValueError("unknown noise model")
    if equal_noise_control and (
        noise_model != "gaussian_reference" or not full_buffers
        or method not in ("committee", "client_fixed_k")
    ):
        raise ValueError("equal-noise control requires full-buffer Gaussian-reference placement arms")
    return FLConfig(
        n_clients=1000, n_selected=100, buffer_size=200, n_rounds=100,
        local_epochs=1, local_lr=lr, clip_norm=clip, seed=seed,
        target_epsilon=10, target_delta=1e-5, dataset="federated_emnist",
        partition="natural", latency_log_std=1.5,
        mode="distributed_adaptive", spending_policy="fixed",
        buffering_mode=buffering_mode,
        retirement_threshold=0, min_eligible=200 if full_buffers or method == "client_fixed_k" else 50,
        use_rdp_safety=True, enforce_privacy_cap=True, exact_noise=True,
        subsample_mode="poisson", server_lr=1, server_momentum=0.9,
        noise_share_source=(method if method in ("committee", "client_fixed_k") else "trusted_curator"),
        experimental_noiseless_control=method == "noiseless_control",
        experimental_gaussian_reference=noise_model == "gaussian_reference",
        committee_size=8, live_privatisers=8, honest_live_floor=8 if equal_noise_control else 6,
        record_model_deltas=equal_noise_control,
    )


def tag(method: str, lr: float, clip: float, seed: int, attempts: int,
        buffering_mode: str = "in_flight") -> str:
    return f"{method}__{buffering_mode}__lr{lr:g}__C{clip:g}__seed{seed}__a{attempts}_h100"


def source_hash() -> str:
    digest = hashlib.sha256((_source_fingerprint() + file_hash(Path(__file__))).encode())
    placement = Path(__file__).with_name("run_emnist_noise_placement.py")
    if placement.exists():
        digest.update(placement.read_bytes())
    return digest.hexdigest()


def run_one(args) -> dict:
    torch.set_num_threads(1)
    full_buffers = getattr(args, "full_buffers", False)
    noise_model = getattr(args, "noise_model", "exact_discrete")
    equal_noise_control = getattr(args, "equal_noise_control", False)
    config = make_config(args.method, args.local_lr, args.clip_norm, args.seed, args.buffering_mode,
                         full_buffers=full_buffers, noise_model=noise_model,
                         equal_noise_control=equal_noise_control)
    identity = tag(args.method, args.local_lr, args.clip_norm, args.seed, args.attempts,
                   args.buffering_mode)
    if full_buffers:
        identity += "__fullK"
    if noise_model != "exact_discrete":
        identity += "__" + noise_model
    if equal_noise_control:
        identity += "__equal_noise"
    path = args.output_dir / f"{identity}.json"
    hashes = {name: file_hash(args.data_dir / name) for name in FILES}
    fingerprint = source_hash()
    split = split_writers(writer_ids(args.data_dir), 1000, 200)
    if path.exists():
        old = json.loads(path.read_text())
        if (old["source_sha256"] != fingerprint or old["data_sha256"] != hashes
                or old["writer_split_sha256"] != split.fingerprint()
                or old["config"] != json.loads(json.dumps(asdict(config), default=list))
                or old["attempts_requested"] != args.attempts):
            raise ValueError(f"existing result has different inputs: {path}")
        print(f"SKIP {identity}", flush=True)
        return old
    external, metadata = load_pilot(args.data_dir, split, batch_size=32, seed=args.seed)
    trace = make_simulation_trace(config)
    trace_digest = hashlib.sha256()
    for array in (trace.latency_rates, trace.latency_draws, trace.inclusion_uniforms):
        trace_digest.update(array.tobytes())
    print(f"START {identity}: {metadata['train_examples']} training examples, "
          f"{metadata['validation_examples']} validation examples", flush=True)
    started = time.perf_counter()
    result = run_simulation(config, external_loaders=external, trace=trace,
                            attempt_limit=args.attempts)
    runtime = time.perf_counter() - started
    if hashes != {name: file_hash(args.data_dir / name) for name in FILES}:
        raise ValueError("EMNIST files changed while training")
    reference_max = max(result.active_accountant_epsilon.values(), default=0)
    if reference_max > config.target_epsilon + 1e-6:
        raise AssertionError("reference cap exceeded")
    if not result.release_accuracies or not np.isfinite(result.release_accuracies).all():
        raise AssertionError("pilot has no finite release accuracies")
    if full_buffers and any(len(cohort) != config.buffer_size
                            for cohort in result.participants_per_round):
        raise AssertionError("full-K comparison released an undersized buffer")
    planned_charges = config.n_rounds * config.buffer_size // config.n_clients
    if full_buffers and max(result.per_client_participation, default=0) > planned_charges:
        raise AssertionError("fixed-policy comparison exceeded its planned per-client charge limit")
    is_private = args.method != "noiseless_control" and noise_model == "exact_discrete"
    reference_accountant = (
        "Poisson lattice RDP, h=1" if args.method == "trusted_curator" else
        "Poisson lattice RDP plus share bridge, h=K=200" if args.method == "client_fixed_k" else
        f"Poisson lattice RDP plus share bridge, h_min={config.honest_live_floor}")
    payload = {
        "status": "exploratory_validation_pilot", "method": args.method,
        "noise_model": noise_model,
        "equal_noise_control": equal_noise_control,
        "noise_approximation": ("none: exact lattice shares" if noise_model == "exact_discrete" else
                                "continuous Gaussian sum surrogate; not the exact discrete protocol"),
        "visibility": "private analysis; contains hidden inclusion outcomes",
        "protocol": protocol_for(args.buffering_mode) | {
            "full_buffers_only": full_buffers or args.method == "client_fixed_k",
            "planned_charges_per_client": planned_charges,
            "noise_model": noise_model,
        }, "config": asdict(config),
        "source_sha256": fingerprint, "data_sha256": hashes,
        **metadata, "initial_model_sha256": result.initial_model_sha256,
        "partition_sha256": result.partition_sha256,
        "trace_sha256": trace_digest.hexdigest(), "model_dimension": result.model_dimension,
        "final_model_sha256": hashlib.sha256(
            result.final_model_params.detach().cpu().numpy().tobytes()).hexdigest(),
        "release_aggregate_sha256": [hashlib.sha256(
            vector.detach().cpu().numpy().tobytes()).hexdigest()
            for vector in result.released_aggregate_deltas],
        "execution_environment": {"python": platform.python_version(),
                                  "torch": torch.__version__, "platform": platform.platform()},
        "runtime_seconds": runtime, "attempts_requested": args.attempts,
        "attempts_executed": len(result.per_round_time),
        "successful_releases": len(result.release_accuracies),
        "validation_accuracy_per_release": result.release_accuracies,
        "validation_balanced_accuracy_per_release": result.release_balanced_accuracy,
        "validation_loss_per_attempt": result.round_losses,
        "mean_validation_accuracy_last_10": float(np.mean(result.release_accuracies[-10:])),
        "final_validation_accuracy": result.final_accuracy,
        "noise_scale_over_C_per_release": result.noise_multiplier_per_round,
        "release_attempt_indices": result.release_attempt_indices,
        "charged_clients_per_release": result.participants_per_round,
        "contributors_per_release": result.contributors_per_round,
        "retired_clients_per_release": result.retired_clients_per_round,
        "per_client_charges": result.per_client_participation,
        "source_model_versions_per_release": result.source_model_versions_per_round,
        "update_staleness_per_release": result.update_staleness_per_round,
        "upload_ids_per_release": result.upload_ids_per_round,
        "job_start_times_per_release": result.job_start_times_per_round,
        "job_completion_times_per_release": result.job_completion_times_per_round,
        "simulated_release_times": result.release_time_per_round,
        "completed_uploads_per_attempt": result.completed_uploads_per_attempt,
        "jobs_started": result.jobs_started,
        "jobs_completed": result.jobs_completed,
        "jobs_cancelled": result.jobs_cancelled,
        "reference_schedule_max_epsilon": reference_max,
        "dp_claim": is_private, "max_accounted_epsilon": reference_max if is_private else None,
        "reference_schedule_accountant": reference_accountant,
        "accountant": (reference_accountant if is_private else
                       "reference ledger only; approximate sampler not certified" if noise_model == "gaussian_reference" else
                       "none: noiseless control"),
    }
    _atomic_json(path, payload)
    print(f"DONE {identity}: validation={payload['mean_validation_accuracy_last_10']:.4f}, "
          f"runtime={runtime:.1f}s", flush=True)
    return payload


def child(args, method: str, lr: float, clip: float) -> Path:
    identity = tag(method, lr, clip, args.seed, args.attempts, args.buffering_mode)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--method", method,
               "--local-lr", str(lr), "--clip-norm", str(clip), "--seed", str(args.seed),
               "--attempts", str(args.attempts), "--data-dir", str(args.data_dir),
               "--output-dir", str(args.output_dir), "--buffering-mode", args.buffering_mode]
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0")
    print(f"LAUNCH {identity}", flush=True)
    with (args.output_dir / f"{identity}.log").open("a") as log:
        completed = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"{identity} failed; see its log")
    print(f"FINISHED {identity}", flush=True)
    return args.output_dir / f"{identity}.json"


def compare(central: dict, pace: dict, control: dict) -> dict:
    for other in (pace, control):
        for field in ("source_sha256", "data_sha256", "writer_split_sha256", "trace_sha256",
                      "initial_model_sha256", "partition_sha256", "model_dimension"):
            if central[field] != other[field]:
                raise ValueError(f"mismatched comparison: {field}")
        allowed = {"noise_share_source", "experimental_noiseless_control"}
        if any(central["config"][key] != value for key, value in other["config"].items()
               if key not in allowed):
            raise ValueError("matched arm configuration differs")
    schedule_fields = ["release_attempt_indices", "charged_clients_per_release",
                       "contributors_per_release", "retired_clients_per_release"]
    if central["config"]["buffering_mode"] == "in_flight":
        schedule_fields += ["upload_ids_per_release", "source_model_versions_per_release",
                            "simulated_release_times"]
    equal_schedule = all(central[field] == other[field] for other in (pace, control)
                         for field in schedule_fields)
    rows = [{key: arm[key] for key in (
        "method", "mean_validation_accuracy_last_10", "final_validation_accuracy",
        "successful_releases", "runtime_seconds", "dp_claim", "max_accounted_epsilon")}
            for arm in (control, central, pace)]
    return {"status": "exploratory_single_seed_validation_comparison", "rows": rows,
            "identical_realised_schedules": equal_schedule,
            "noise_only_interpretation_allowed": equal_schedule,
            "pace_minus_curator_accuracy_pp": 100 * (
                pace["mean_validation_accuracy_last_10"] - central["mean_validation_accuracy_last_10"]),
            "test_images_accessed": False,
            "next_step": "freeze tuning choices before a separate multi-seed test evaluation"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--local-lr", type=float, default=0.05)
    parser.add_argument("--clip-norm", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--buffering-mode", choices=("in_flight", "round_selection"),
                        default="in_flight")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "federated_emnist")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "emnist_inflight_pilot")
    args = parser.parse_args()
    if not 1 <= args.attempts <= 100 or not 1 <= args.jobs <= 4 or args.seed < 0:
        parser.error("attempts must be 1..100, jobs 1..4, seed nonnegative")
    if args.dry_run:
        print(json.dumps(protocol_for(args.buffering_mode), indent=2))
        return
    args.data_dir, args.output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    if args.prepare_data:
        provenance = prepare_data(args.data_dir)
        _atomic_json(args.output_dir / "data_provenance.json", provenance)
        print(json.dumps(provenance, indent=2), flush=True)
        return
    if args.all:
        _atomic_json(args.output_dir / "protocol.json", protocol_for(args.buffering_mode))
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            paths = list(executor.map(lambda setting: child(args, "trusted_curator", *setting), GRID))
        arms = [json.loads(path.read_text()) for path in paths]
        # Grid order deterministically breaks validation ties.
        best = max(arms, key=lambda arm: arm["mean_validation_accuracy_last_10"])
        lr, clip = best["config"]["local_lr"], best["config"]["clip_norm"]
        _atomic_json(args.output_dir / "selected_validation_setting.json", {
            "local_lr": lr, "clip_norm": clip, "criterion": PROTOCOL["selection"],
            "candidate_results": [str(path) for path in paths], "test_images_accessed": False})
        with ThreadPoolExecutor(max_workers=min(args.jobs, 2)) as executor:
            paths = list(executor.map(lambda method: child(args, method, lr, clip),
                                      ("committee", "noiseless_control")))
        pace, control = [json.loads(path.read_text()) for path in paths]
        report = compare(best, pace, control)
        _atomic_json(args.output_dir / "pilot_summary.json", report)
        print(json.dumps(report, indent=2), flush=True)
    elif args.method:
        run_one(args)
    else:
        parser.error("choose --prepare-data, --all, --dry-run, or --method")


if __name__ == "__main__":
    main()

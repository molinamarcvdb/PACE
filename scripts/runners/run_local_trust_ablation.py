"""Frozen overnight trust/noise-floor and policy-sensitivity utility study.

Real EMNIST training; Gaussian-reference aggregate laws, NOT measured TEE,
network, malicious-client execution or native cryptographic performance.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from asyncddp.federated_emnist import FILES, file_hash, load_pilot, split_writers, writer_ids
from asyncddp.policy_suitability import PolicyStudyConfig, assignment_order, audit_policy_study, run_policy_study
from asyncddp.reference_training import DeviceClientRunner, DeviceEvaluator
from run_policy_suitability import loader_class_counts, make_trace, save_trace
from run_policy_characterization import reference_deadline, trace_digest
from run_g3_study import _atomic_json

SEEDS = (14, 15, 16, 17, 18)
SENSITIVITY_SEEDS = SEEDS[:3]
SCENARIOS = {
    "severe": {"std": 1.5},
    "moderate": {"std": .75},
    "equal": {"std": 0.},
    "small_buffer": {"std": 1.5, "buffer_size": 50},
    "large_buffer": {"std": 1.5, "buffer_size": 500},
    "sampling_quarter": {"std": 1.5, "q": .25},
    "no_subsampling": {"std": 1.5, "q": 1.},
    "tight_budget": {"std": 1.5, "epsilon": 8.},
    "loose_budget": {"std": 1.5, "epsilon": 16.},
    "short_horizon": {"std": 1.5, "horizon": 50},
    "long_horizon": {"std": 1.5, "horizon": 200},
}
POLICIES = ("fixed", "defer_fixed", "defer_forecast")
PROTOCOL = {
    "version": 1,
    "frozen_on": "2026-10-14 Europe/Paris",
    "question": "separate trust/noise placement, honest-floor utility cost, and robustness of bounded deferral",
    "base_config": asdict(PolicyStudyConfig()),
    "scenarios": SCENARIOS,
    "main_seeds": list(SEEDS), "sensitivity_seeds": list(SENSITIVITY_SEEDS),
    "policy": "fixed calibration and deferral target use min(T,ceil(2*T*K/n)) charges; not an assumed actual count",
    "deferral": "unchanged public-history forecast, 2K candidate bound, one extra initial-fill interval, earliest fallback",
    "noise_floor": "all contributors honest in utility runs; calibrate for a floor h, generating total variance (M/h)*s^2; ledger credits only the guaranteed reference scale s",
    "variance_ratios": [1., 4/3, 2.],
    "placements": "one coupled draw of the Gaussian aggregate law represents central/client/committee placement; exact matched controls validate numerical equivalence, not independent cryptographic executions",
    "floor_controls": "same M/h for client and committee shares; each eligible client contributes noise even when its hidden data inclusion coin is zero",
    "tee": "ideal trusted central-DP utility reference only; no TEE hardware, rollback, attestation or KMS benchmark",
    "privacy": "alpha=3 RDP reference, delta=1e-5, actual per-client prefix caps, clipping/rounding sensitivity, discarded uploads uncharged",
    "data": "official EMNIST-62: same 1000 natural training writers and 200 disjoint validation writers; split seed 20261009; held-out test writers untouched",
    "assignment": "independent writer-to-speed assignment; prior completed study already includes both directions of continuous data-latency correlation",
    "training": "same CNN/local SGD/server momentum; EMA .9 validation-only, no accuracy-guided policy or checkpoint selection",
    "primary": "mean accuracy over last ten releases by policy-independent time for T full first-arrival buffers with no retirement",
    "secondary": "common release count, raw/EMA, digit/letter accuracy, retention, slow-tertile coverage and absolute contributions, work waste, staleness, noise, time",
    "uncertainty": "paired seed differences and sample SD; sensitivity cells have three seeds, main cells five; no universal optimum or significance claims",
    "scope": "Gaussian-reference utility; CPU/MPS are execution backends, not simulated deployment devices",
    "stopping": "complete frozen grid; do not change policies after seeing accuracy; native prototype benchmarks deferred to larger machine",
}


def training_grid():
    specs = []
    for scenario in SCENARIOS:
        seeds = SEEDS if scenario in ("severe", "moderate", "equal") else SENSITIVITY_SEEDS
        for seed in seeds:
            for policy in POLICIES:
                specs.append(dict(scenario=scenario, policy=policy, seed=seed,
                                  location="committee", variance_ratio=1., role="policy"))
    for scenario in ("severe", "moderate", "equal"):
        for seed in SEEDS:
            for ratio in (4/3, 2.):
                specs.append(dict(scenario=scenario, policy="fixed", seed=seed,
                                  location="committee", variance_ratio=ratio, role="noise_floor"))
        # Three complete-training equivalence checks at each speed regime:
        # ideal central/client/committee at ratio one, and matched floor shares.
        for location, ratio in (("client", 1.), ("trusted_curator", 1.),
                                ("client", 4/3), ("client", 2.)):
            specs.append(dict(scenario=scenario, policy="fixed", seed=SEEDS[0],
                              location=location, variance_ratio=ratio, role="placement_control"))
    return specs


def job_name(spec):
    ratio = {1.: "1", 4/3: "4of3", 2.: "2"}[spec["variance_ratio"]]
    return f"{spec['scenario']}__{spec['policy']}__{spec['location']}__var{ratio}__seed{spec['seed']}"


def config_options(spec):
    setup = SCENARIOS[spec["scenario"]]
    cfg = replace(PolicyStudyConfig(seed=spec["seed"]),
                  **{k: v for k, v in setup.items() if k != "std"})
    planned = min(cfg.horizon, math.ceil(2*cfg.horizon*cfg.buffer_size/cfg.n_clients))
    if spec["policy"] == "defer_forecast":
        options = {"arm": "committee_forecast"}
    else:
        options = {"arm": "client_fixed_mean", "fixed_planned_charges": planned,
                   "fixed_noise_location": spec["location"]}
    if spec["policy"].startswith("defer"):
        options.update(deferral_planned_charges=planned, deferral_wait_fraction=1.)
    options["noise_variance_inflation"] = spec["variance_ratio"]
    return cfg, options


def fingerprint():
    paths = sorted((ROOT/"asyncddp").rglob("*.py")) + [Path(__file__)]
    paths += [Path(__file__).with_name(n) for n in (
        "run_policy_suitability.py", "run_policy_characterization.py", "run_g3_study.py",
        "run_federated_emnist_pilot.py")]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def run_one(args, spec):
    torch.set_num_threads(args.threads)
    cfg, options = config_options(spec)
    source = fingerprint()
    data_hashes = {name: file_hash(args.data_dir/name) for name in FILES}
    split = split_writers(writer_ids(args.data_dir), cfg.n_clients, 200)
    path = args.output_dir/(job_name(spec)+".json")
    if path.exists():
        old = json.loads(path.read_text())
        for key, value in (("source_sha256", source), ("protocol", PROTOCOL),
                           ("spec", spec), ("data_sha256", data_hashes),
                           ("config", asdict(cfg)), ("writer_split_sha256", split.fingerprint()),
                           ("training_device", args.device), ("torch_threads", args.threads)):
            if old[key] != value:
                raise ValueError("cannot resume a changed experiment: "+key)
        audit_policy_study(old)
        print("SKIP", path.name, flush=True)
        return path
    trace = make_trace(spec["seed"], SCENARIOS[spec["scenario"]]["std"], cfg)
    trace_dir = args.output_dir/("traces_"+spec["scenario"])
    trace_dir.mkdir(exist_ok=True)
    trace_name = save_trace(trace_dir, trace, SCENARIOS[spec["scenario"]]["std"], cfg.seed)
    external, metadata = load_pilot(args.data_dir, split, seed=cfg.seed)
    loaders, validation, _, _ = external
    counts = loader_class_counts(loaders)
    order = assignment_order(counts, trace.latency_rates, "independent", cfg.seed)
    started = time.perf_counter()
    print("START", path.name, json.dumps(options), flush=True)
    payload = run_policy_study(cfg, loaders=[loaders[int(i)] for i in order],
        validation=validation, trace=trace, ema_decay=.9, **options,
        client_runner=DeviceClientRunner(args.device), evaluator=DeviceEvaluator(args.device),
        progress=lambda r: print(f"release={r['release']} EMA={100*r['ema_accuracy']:.2f}% "
            f"sigma_ref/C={r['sigma_over_C']:.4f} sigma_generated/C={r['effective_sigma_over_C']:.4f} "
            f"retired={r['retired_count']} time={r['time']:.4f} "
            f"elapsed={time.perf_counter()-started:.1f}s", flush=True))
    if data_hashes != {name: file_hash(args.data_dir/name) for name in FILES}:
        raise ValueError("official data changed during a run")
    tertiles = np.empty(cfg.n_clients, dtype=int)
    for group, clients in enumerate(np.array_split(np.argsort(trace.latency_rates, kind="stable"), 3)):
        tertiles[clients] = group
    payload.update(spec=spec, protocol=PROTOCOL, policy=spec["policy"], setup=spec["scenario"],
        seed=cfg.seed, policy_options=options, source_sha256=source, data_sha256=data_hashes,
        **metadata, training_device=args.device, torch_threads=args.threads,
        execution_environment={"python": platform.python_version(), "torch": torch.__version__,
                               "platform": platform.platform()},
        assigned_writer_order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
        device_to_writer_index=order.tolist(), offline_device_class_counts=counts[order].tolist(),
        validation_class_counts=np.bincount(validation.dataset.tensors[1].numpy(), minlength=62).tolist(),
        latency_tertile_by_client=tertiles.tolist(), trace_sha256=trace_digest(trace),
        trace_file=trace_dir.name+"/"+trace_name, comparison_deadline=reference_deadline(cfg, trace),
        runtime_seconds=time.perf_counter()-started, test_writers_accessed=False)
    payload["audit"] = audit_policy_study(payload)
    _atomic_json(path, payload)
    print("DONE", path.name, f"seconds={payload['runtime_seconds']:.1f}", flush=True)
    return path


def child(args, spec):
    index = training_grid().index(spec)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--case", str(index),
               "--output-dir", str(args.output_dir), "--data-dir", str(args.data_dir),
               "--device", args.device, "--threads", str(args.threads)]
    print("LAUNCH", job_name(spec), flush=True)
    with (args.output_dir/(job_name(spec)+".log")).open("a") as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT,
            env=dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                     OPENBLAS_NUM_THREADS=str(args.threads), PYTHONHASHSEED="0"))
    print("FINISHED", job_name(spec), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--all", action="store_true")
    modes.add_argument("--case", type=int)
    modes.add_argument("--dry-run", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data"/"federated_emnist")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    grid = training_grid()
    if not 1 <= args.jobs <= 6 or not 1 <= args.threads <= 4:
        parser.error("use 1..6 workers and 1..4 CPU threads")
    if args.device == "mps" and args.jobs != 1:
        parser.error("MPS runs use one process to avoid GPU contention")
    if args.dry_run:
        print(json.dumps({"protocol": PROTOCOL, "training_runs": len(grid), "grid": grid}, indent=2))
        return
    args.output_dir = args.output_dir.resolve(); args.data_dir = args.data_dir.resolve()
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.case is not None:
        if not 0 <= args.case < len(grid): parser.error("case out of range")
        run_one(args, grid[args.case]); return
    manifest = {"protocol": PROTOCOL, "grid": grid, "training_runs": len(grid),
                "source_sha256": fingerprint(), "training_device": args.device, "threads": args.threads}
    destination = args.output_dir/"manifest.json"
    if destination.exists() and json.loads(destination.read_text()) != manifest:
        raise ValueError("existing manifest differs; preserve it and use a fresh directory")
    _atomic_json(destination, manifest)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(child, args, spec) for spec in grid]
        for completed, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f"COMPLETE {completed}/{len(grid)}", flush=True)
    _atomic_json(args.output_dir/"completion.json", {"completed": len(grid), "source_sha256": fingerprint()})
    print("ALL", len(grid), "RUNS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

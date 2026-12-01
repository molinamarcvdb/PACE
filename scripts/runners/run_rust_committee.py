"""EMNIST training whose every release is a real PACE release by the Rust committee.

Same writers, traces, seeds, CNN and fixed public policy as
run_reference_baselines.py (arms pace_reference and pace_mean), but the
aggregate is opened by ``native/pace`` through ``pace_native``: masked
uploads, exact discrete-Gaussian noise from m privatisers, the consistency
check, commit-before-open and threshold opening. The committee keeps its own
ledgers; every release asserts they retire exactly the clients the
simulator retires. Accuracy differences against the Gaussian-reference arm
come only from the protocol's noise (discrete, and m/h_min times the target
variance when every member is online).

    python scripts/runners/run_rust_committee.py --all --output-dir RUNS --jobs 6
    python scripts/runners/run_rust_committee.py --case 0 --horizon 3 --output-dir SMOKE
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from asyncddp.federated_emnist import FILES, file_hash, load_pilot, split_writers, writer_ids
from asyncddp.policy_suitability import (ACCOUNTANTS, PolicyStudyConfig, PublicHistoryBudget, assignment_order,
                                         audit_policy_study, run_policy_study)
from asyncddp.reference_training import DeviceClientRunner, DeviceEvaluator
from asyncddp.rust_committee import RustCommittee
from run_policy_suitability import loader_class_counts, make_trace, save_trace
from run_policy_characterization import reference_deadline, trace_digest
from run_g3_study import _atomic_json
from run_local_trust_ablation import SCENARIOS, SEEDS
from run_reference_baselines import SPEEDS, config_options, fingerprint

ARMS = ("pace_reference", "pace_mean")
PROTOCOL = {
    "version": 2,
    "amended": "2026-11-04: version 2 adds --accountant v2 (tighter RDP-to-DP conversion, filter at"
               " delta 7.9e-6), passed to the committee's own ledgers; v1 is the default",
    "question": "EMNIST utility with every release opened by the Rust PACE committee",
    "base_config": asdict(PolicyStudyConfig()),
    "speeds": {name: SCENARIOS[name] for name in SPEEDS},
    "seeds": list(SEEDS),
    "arms": {arm: "as in run_reference_baselines.py, aggregate opened by native/pace" for arm in ARMS},
    "committee": {"profile": "pace128-ring", "m": 8, "f_p": 1, "d_p": 0, "kappa": 3},
}


def training_grid(arms=ARMS):
    return [{"scenario": s, "arm": a, "seed": seed} for s in SPEEDS for seed in SEEDS for a in arms]


def job_name(spec):
    return f"{spec['scenario']}__{spec['arm']}_rust__seed{spec['seed']}"


def committee_for(cfg, options, dimension):
    budget = PublicHistoryBudget(cfg, dimension)
    sigma = budget.min_noise(budget.limit / options["fixed_planned_charges"])
    c = PROTOCOL["committee"]
    return RustCommittee(n_clients=cfg.n_clients, buffer_size=cfg.buffer_size, dimension=dimension,
                         num_levels=cfg.num_levels, sampling_rate=cfg.q, epsilon=cfg.epsilon,
                         delta=cfg.delta, alpha=cfg.alpha, sigma_over_C=sigma, m=c["m"], f_p=c["f_p"],
                         d_p=c["d_p"], kappa=c["kappa"], profile=c["profile"],
                         improved_conversion=cfg.rdp_conversion == "improved")


def run_one(args, spec):
    torch.set_num_threads(args.threads)
    cfg, options = config_options(spec)
    cfg = replace(cfg, **ACCOUNTANTS[args.accountant])
    if args.q is not None:
        cfg = replace(cfg, q=args.q)  # sampling-rate override, e.g. q = 1 (no subsampling)
    if args.horizon is not None:
        cfg = replace(cfg, horizon=args.horizon)
        options["fixed_planned_charges"] = min(cfg.horizon, options["fixed_planned_charges"])
    path = args.output_dir/(job_name(spec)+".json")
    if path.exists():
        print("SKIP", path.name, flush=True)
        return path
    source = fingerprint()
    data_hashes = {name: file_hash(args.data_dir/name) for name in FILES}
    split = split_writers(writer_ids(args.data_dir), cfg.n_clients, 200)
    std = SCENARIOS[spec["scenario"]]["std"]
    trace = make_trace(spec["seed"], std, cfg)
    trace_dir = args.output_dir/("traces_"+spec["scenario"])
    trace_dir.mkdir(exist_ok=True)
    trace_name = save_trace(trace_dir, trace, std, cfg.seed)
    external, metadata = load_pilot(args.data_dir, split, seed=cfg.seed)
    loaders, validation, _, _ = external
    counts = loader_class_counts(loaders)
    order = assignment_order(counts, trace.latency_rates, "independent", cfg.seed)
    torch.manual_seed(cfg.seed)
    from asyncddp.model import MnistCNN, get_model_params
    dimension = get_model_params(MnistCNN(cfg.num_classes)).numel()
    committee = committee_for(cfg, options, dimension)
    started = time.perf_counter()
    print("START", path.name, json.dumps(options), json.dumps(committee.parameters), flush=True)
    payload = run_policy_study(cfg, loaders=[loaders[int(i)] for i in order],
        validation=validation, trace=trace, ema_decay=.9, **options, secure_aggregator=committee,
        client_runner=DeviceClientRunner(args.device), evaluator=DeviceEvaluator(args.device),
        progress=lambda r: print(f"release={r['release']} EMA={100*r['ema_accuracy']:.2f}% "
            f"sigma/C={r['sigma_over_C']:.4f} released_sigma/C={r['effective_sigma_over_C']:.4f} "
            f"retired={r['retired_count']} release_ms={r['secure_aggregation']['total_ms']:.0f} "
            f"elapsed={time.perf_counter()-started:.1f}s", flush=True))
    payload.update(spec=spec, protocol=PROTOCOL, policy="fixed", setup=spec["scenario"],
        baseline_arm=spec["arm"], secure_aggregation=committee.summary(), seed=cfg.seed,
        policy_options=options, source_sha256=source, data_sha256=data_hashes, **metadata,
        training_device=args.device, torch_threads=args.threads,
        execution_environment={"python": platform.python_version(), "torch": torch.__version__,
                               "numpy": np.__version__, "platform": platform.platform()},
        assigned_writer_order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
        trace_sha256=trace_digest(trace), trace_file=trace_dir.name+"/"+trace_name,
        comparison_deadline=reference_deadline(cfg, trace),
        runtime_seconds=time.perf_counter()-started, test_writers_accessed=False)
    payload["audit"] = audit_policy_study(payload)
    _atomic_json(path, payload)
    print("DONE", path.name, f"seconds={payload['runtime_seconds']:.1f}", flush=True)
    return path


def child(args, spec):
    index = training_grid(args.arms).index(spec)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--case", str(index),
               "--arms", ",".join(args.arms), "--output-dir", str(args.output_dir),
               "--data-dir", str(args.data_dir), "--device", args.device, "--threads", str(args.threads)]
    if args.q is not None:
        command += ["--q", str(args.q)]
    command += ["--accountant", args.accountant]
    print("LAUNCH", job_name(spec), flush=True)
    with (args.output_dir/(job_name(spec)+".log")).open("a") as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT,
            env=dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                     OPENBLAS_NUM_THREADS=str(args.threads), RAYON_NUM_THREADS=str(args.threads),
                     PYTHONHASHSEED="0"))
    print("FINISHED", job_name(spec), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--all", action="store_true")
    modes.add_argument("--case", type=int)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data"/"federated_emnist")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizon", type=int, help="smoke test only: shorten T for --case")
    parser.add_argument("--q", type=float, help="override the sampling rate q (default: the frozen config)")
    parser.add_argument("--arms", type=lambda text: tuple(text.split(",")), default=ARMS)
    parser.add_argument("--accountant", choices=sorted(ACCOUNTANTS), default="v1",
                        help="v1: frozen accountant; v2: tighter RDP conversion, filter at delta 7.9e-6")
    args = parser.parse_args()
    if any(arm not in ARMS for arm in args.arms):
        parser.error("arms must be from: " + ",".join(ARMS))
    grid = training_grid(args.arms)
    args.output_dir = args.output_dir.resolve(); args.data_dir = args.data_dir.resolve()
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.case is not None:
        run_one(args, grid[args.case]); return
    _atomic_json(args.output_dir/"manifest.json", {"protocol": PROTOCOL, "arms": list(args.arms), "grid": grid,
                 "source_sha256": fingerprint(), "training_device": args.device, "threads": args.threads,
                 **({"accountant": args.accountant} if args.accountant != "v1" else {})})
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(child, args, spec) for spec in grid]
        for completed, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f"COMPLETE {completed}/{len(grid)}", flush=True)
    print("ALL", len(grid), "RUNS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

"""EMNIST reference baselines for the PACE utility comparison.

Real EMNIST training with the Gaussian-reference aggregate law of
run_local_trust_ablation.py, on the same writers, speed traces and seeds.
Arms, all with the fixed public policy:

  pace_reference      per-client caps enforced, noise for the planned count
  noiseless           clipping and quantisation only; no noise, no caps
  unenforced_mean     population calibration for T*K/n charges, no caps
  unenforced_planned  PACE's noise multiplier, no caps (isolates retirement)
  local_dp            caps enforced; every client noises its own upload at the
                      same per-client scale, so the aggregate variance is K
                      times the reference variance
  pace_mean           caps enforced at the population calibration (T*K/n
                      charges), isolating the choice of planned charge count
  pace_adaptive       caps enforced; the committee calibrates each buffer's
                      noise after it forms (Eq. 8), for the smallest
                      remaining allowance per forecast charge in the buffer

pace_reference repeats the existing committee arm in this environment so
that every paired difference is computed within one software stack.
Unenforced and noiseless arms make no DP claim; their realised per-client
charges are recorded for reporting.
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
from asyncddp.policy_suitability import ACCOUNTANTS, PolicyStudyConfig, assignment_order, audit_policy_study, run_policy_study
from asyncddp.reference_training import DeviceClientRunner, DeviceEvaluator
from run_policy_suitability import loader_class_counts, make_trace, save_trace
from run_policy_characterization import reference_deadline, trace_digest
from run_g3_study import _atomic_json
from run_local_trust_ablation import SCENARIOS, SEEDS
from run_capacity_policy import TestScoringEvaluator, load_test_writers

SPEEDS = ("severe", "moderate", "equal")
ARMS = ("pace_reference", "noiseless", "unenforced_mean", "unenforced_planned", "local_dp",
        "pace_mean", "pace_adaptive")
PROTOCOL = {
    "version": 4,
    "frozen_on": "2026-10-27 Europe/Paris",
    "amended": "2026-11-04: version 3 adds --test-eval, which reruns the frozen arms unchanged and"
               " also scores the EMA model on the official test portions of the held-out test"
               " writers after every release (final evaluation only; no choice depends on it);"
               " 2026-11-04: version 4 adds --accountant v2: the RDP-to-DP conversion of Canonne-Kamath-Steinke (Prop. 12) and the filter at delta 7.9e-6, so delta_comp <= 1e-5; v1 (default) is the frozen accountant; schedules and charge counts are unchanged, only the multipliers they map to",
    "question": "non-private reference, cost of per-client enforcement, and local-DP baseline for the EMNIST utility study",
    "base_config": asdict(PolicyStudyConfig()),
    "speeds": {name: SCENARIOS[name] for name in SPEEDS},
    "seeds": list(SEEDS),
    "arms": {
        "pace_reference": "fixed policy, min(T,ceil(2TK/n)) planned charges, caps enforced, reference variance",
        "noiseless": "same clipping and quantisation, no aggregate noise, no caps; no DP",
        "unenforced_mean": "population calibration for ceil(TK/n) charges, no caps; realised charges reported",
        "unenforced_planned": "PACE noise multiplier, no caps; realised charges reported",
        "local_dp": "caps enforced, each upload carries the per-client scale; aggregate variance K times reference",
        "pace_mean": "caps enforced, noise calibrated for ceil(TK/n) charges",
        "pace_adaptive": "caps enforced, committee_forecast policy: post-buffer sigma_t for the buffer's smallest allowance per forecast charge",
    },
    "endpoints": "common release count and the policy-independent public deadline, as in the local ablation",
    "training": "same CNN/local SGD/server momentum; EMA .9 validation-only",
    "data": "official EMNIST-62: same 1000 training writers and 200 validation writers; split seed 20261009; test writers untouched",
    "uncertainty": "five paired seeds per cell; paired differences against pace_reference in this environment",
}


def training_grid(arms=ARMS):
    return [dict(scenario=scenario, arm=arm, seed=seed)
            for scenario in SPEEDS for arm in arms for seed in SEEDS]


def job_name(spec):
    return f"{spec['scenario']}__{spec['arm']}__seed{spec['seed']}"


def config_options(spec):
    cfg = replace(PolicyStudyConfig(seed=spec["seed"]),
                  **{k: v for k, v in SCENARIOS[spec["scenario"]].items() if k != "std"})
    planned = min(cfg.horizon, math.ceil(2*cfg.horizon*cfg.buffer_size/cfg.n_clients))
    mean = min(cfg.horizon, math.ceil(cfg.horizon*cfg.buffer_size/cfg.n_clients))
    options = {"arm": "client_fixed_mean", "fixed_planned_charges": planned,
               "fixed_noise_location": "committee"}
    arm = spec["arm"]
    if arm == "noiseless":
        options.update(enforce_caps=False, noise_free=True)
    elif arm == "unenforced_mean":
        options.update(enforce_caps=False, fixed_planned_charges=mean)
    elif arm == "unenforced_planned":
        options.update(enforce_caps=False)
    elif arm == "local_dp":
        options.update(fixed_noise_location="client", noise_variance_inflation=float(cfg.buffer_size))
    elif arm == "pace_mean":
        options.update(fixed_planned_charges=mean)
    elif arm == "pace_adaptive":
        options = {"arm": "committee_forecast"}
    return cfg, options


def fingerprint():
    paths = sorted((ROOT/"asyncddp").rglob("*.py")) + [Path(__file__)]
    paths += [Path(__file__).with_name(n) for n in (
        "run_policy_suitability.py", "run_policy_characterization.py", "run_g3_study.py",
        "run_local_trust_ablation.py", "run_capacity_policy.py")]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def run_one(args, spec):
    torch.set_num_threads(args.threads)
    cfg, options = config_options(spec)
    cfg = replace(cfg, **ACCOUNTANTS[args.accountant])
    if args.q is not None:
        cfg = replace(cfg, q=args.q)  # sampling-rate override, e.g. q = 1 (no subsampling)
    if args.horizon is not None:
        cfg = replace(cfg, horizon=args.horizon)
        if "fixed_planned_charges" in options:
            options["fixed_planned_charges"] = min(cfg.horizon, options["fixed_planned_charges"])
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
    std = SCENARIOS[spec["scenario"]]["std"]
    trace = make_trace(spec["seed"], std, cfg)
    trace_dir = args.output_dir/("traces_"+spec["scenario"])
    trace_dir.mkdir(exist_ok=True)
    trace_name = save_trace(trace_dir, trace, std, cfg.seed)
    external, metadata = load_pilot(args.data_dir, split, seed=cfg.seed)
    loaders, validation, _, _ = external
    counts = loader_class_counts(loaders)
    order = assignment_order(counts, trace.latency_rates, "independent", cfg.seed)
    evaluator, test_info = DeviceEvaluator(args.device), {}
    if args.test_eval:
        test_loader, test_writers, test_examples = load_test_writers(args.data_dir, split)
        evaluator = TestScoringEvaluator(evaluator, test_loader)
        test_info = {"test_writers_with_examples": test_writers, "test_examples": test_examples}
    started = time.perf_counter()
    print("START", path.name, json.dumps(options), flush=True)
    payload = run_policy_study(cfg, loaders=[loaders[int(i)] for i in order],
        validation=validation, trace=trace, ema_decay=.9, **options,
        client_runner=DeviceClientRunner(args.device), evaluator=evaluator,
        progress=lambda r: print(f"release={r['release']} EMA={100*r['ema_accuracy']:.2f}% "
            f"sigma_ref/C={r['sigma_over_C']:.4f} sigma_generated/C={r['effective_sigma_over_C']:.4f} "
            f"retired={r['retired_count']} max_eps={r['max_reference_epsilon']:.2f} "
            f"time={r['time']:.4f} elapsed={time.perf_counter()-started:.1f}s", flush=True))
    if data_hashes != {name: file_hash(args.data_dir/name) for name in FILES}:
        raise ValueError("official data changed during a run")
    tertiles = np.empty(cfg.n_clients, dtype=int)
    for group, clients in enumerate(np.array_split(np.argsort(trace.latency_rates, kind="stable"), 3)):
        tertiles[clients] = group
    payload.update(spec=spec, protocol=PROTOCOL,
        policy="adaptive" if spec["arm"] == "pace_adaptive" else "fixed", setup=spec["scenario"],
        baseline_arm=spec["arm"], seed=cfg.seed, policy_options=options, source_sha256=source,
        data_sha256=data_hashes, **metadata, training_device=args.device, torch_threads=args.threads,
        execution_environment={"python": platform.python_version(), "torch": torch.__version__,
                               "numpy": np.__version__, "platform": platform.platform()},
        assigned_writer_order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
        device_to_writer_index=order.tolist(), offline_device_class_counts=counts[order].tolist(),
        validation_class_counts=np.bincount(validation.dataset.tensors[1].numpy(), minlength=62).tolist(),
        latency_tertile_by_client=tertiles.tolist(), trace_sha256=trace_digest(trace),
        trace_file=trace_dir.name+"/"+trace_name, comparison_deadline=reference_deadline(cfg, trace),
        runtime_seconds=time.perf_counter()-started, test_writers_accessed=args.test_eval, **test_info)
    if args.test_eval:
        if len(evaluator.ema_test) != len(payload["releases"]):
            raise AssertionError("one test score per release expected")
        for row, accuracy in zip(payload["releases"], evaluator.ema_test):
            row["ema_test_accuracy"] = accuracy
    payload["audit"] = audit_policy_study(payload)
    _atomic_json(path, payload)
    print("DONE", path.name, f"seconds={payload['runtime_seconds']:.1f}", flush=True)
    return path


def child(args, spec):
    index = training_grid(args.arms).index(spec)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--case", str(index),
               "--arms", ",".join(args.arms),
               "--output-dir", str(args.output_dir), "--data-dir", str(args.data_dir),
               "--device", args.device, "--threads", str(args.threads)]
    if args.q is not None:
        command += ["--q", str(args.q)]
    if args.test_eval:
        command.append("--test-eval")
    command += ["--accountant", args.accountant]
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
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data"/"federated_emnist")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizon", type=int, help="smoke test only: shorten T for --case")
    parser.add_argument("--q", type=float, help="override the sampling rate q (default: the frozen config)")
    parser.add_argument("--arms", type=lambda text: tuple(text.split(",")), default=ARMS,
                        help="comma-separated subset of arms (default: all)")
    parser.add_argument("--accountant", choices=sorted(ACCOUNTANTS), default="v1",
                        help="v1: frozen accountant; v2: tighter RDP conversion, filter at delta 7.9e-6")
    parser.add_argument("--test-eval", action="store_true",
                        help="also score the EMA model on held-out test writers (final evaluation only)")
    args = parser.parse_args()
    if not args.arms or any(arm not in ARMS for arm in args.arms) or len(set(args.arms)) != len(args.arms):
        parser.error("arms must be distinct names from: " + ",".join(ARMS))
    grid = training_grid(args.arms)
    if not 1 <= args.jobs <= 24 or not 1 <= args.threads <= 4:
        parser.error("use 1..24 workers and 1..4 CPU threads")
    if args.horizon is not None and args.case is None:
        parser.error("--horizon is a smoke-test option for a single --case")
    if args.dry_run:
        print(json.dumps({"protocol": PROTOCOL, "training_runs": len(grid),
                          "grid": [dict(spec, options=config_options(spec)[1]) for spec in grid]}, indent=2))
        return
    args.output_dir = args.output_dir.resolve(); args.data_dir = args.data_dir.resolve()
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.case is not None:
        if not 0 <= args.case < len(grid): parser.error("case out of range")
        run_one(args, grid[args.case]); return
    manifest = {"protocol": PROTOCOL, "arms": list(args.arms), "grid": grid, "training_runs": len(grid),
                **({"test_eval": True} if args.test_eval else {}),
                **({"accountant": args.accountant} if args.accountant != "v1" else {}),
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

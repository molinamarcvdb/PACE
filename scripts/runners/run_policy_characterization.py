"""Frozen policy/placement characterization with fresh paired training seeds.

Schedule-only results describe budget, noise and participation, never accuracy.
Training uses real EMNIST jobs and the same Gaussian-reference mechanism.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import itertools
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
from asyncddp.inflight import InFlightScheduler
from run_policy_suitability import loader_class_counts, make_trace, save_trace, source_fingerprint
from run_g3_study import _atomic_json

POLICIES = ("fixed_expected", "fixed_double", "fixed_horizon", "upload_forecast", "buffer_forecast")
CONTROL = "fixed_placement_control"
SEEDS = (4, 5, 6, 7, 8)
SETUPS = {
    "equal_speed": {"assignment": "independent", "std": 0., "K": 200, "epsilon": 10.},
    "moderate_speed": {"assignment": "independent", "std": .75, "K": 200, "epsilon": 10.},
    "independent": {"assignment": "independent", "std": 1.5, "K": 200, "epsilon": 10.},
    "digits_fast": {"assignment": "digits_fast", "std": 1.5, "K": 200, "epsilon": 10.},
    "digits_slow": {"assignment": "digits_slow", "std": 1.5, "K": 200, "epsilon": 10.},
    "small_buffer": {"assignment": "independent", "std": 1.5, "K": 50, "epsilon": 10.},
    "tight_budget": {"assignment": "independent", "std": 1.5, "K": 200, "epsilon": 8.},
    "loose_budget": {"assignment": "independent", "std": 1.5, "K": 200, "epsilon": 16.},
}
PROTOCOL = {
    "version": 1,
    "question": "which explicit budget-allocation policy is preferable under speed, data, buffer and budget changes?",
    "seeds": list(SEEDS), "setups": SETUPS, "policies": list(POLICIES),
    "fixed_expected": "constant Gaussian sum scale calibrated for ceil(T*K/n) charges; check actual next charge before every job and opening",
    "fixed_double": "same rule, calibrated for min(2*ceil(T*K/n),T) charges",
    "fixed_horizon": "same rule, calibrated for T charges; retain clients for the full release horizon",
    "upload_forecast": "five-release public-history prior, worst-active-pool scale announced at each job start; immutable shares and actual mixed-age sum variance; whole-buffer retry on cap failure",
    "buffer_forecast": "identical forecast, applied only to completed buffer clients, then common noise added by committee",
    "placement_control": "fixed_expected noise moved to committee; every raw/EMA model hash, buffer, charge and retirement must match fixed_expected exactly",
    "client_forecast_scope": "one implementable conservative pre-upload common-noise policy; not all possible client-side policies or regrouping strategies",
    "privacy": "same fixed Renyi order 3, delta 1e-5, per-client cap at every prefix, same rounding sensitivity and q=0.5; honest contributors in all arms",
    "ema": {"decay": .9, "feeds_training": False, "selection": "fixed, no accuracy-driven decay search"},
    "learning": {key:value for key,value in asdict(PolicyStudyConfig()).items()
                 if key not in ("seed", "buffer_size", "epsilon")},
    "data": "same official EMNIST-62 split: 1000 training writers, 200 disjoint validation writers; test untouched",
    "policy_inputs": "public charge counts, remaining budgets, public horizon and buffer size only; no private class histograms or future trace access",
    "primary": "EMA accuracy at a public-trace reference deadline: time needed for T full buffers without retirement, fixed independently of the tested policy; also raw accuracy and common-release-count results",
    "accuracy_summary": "last ten available releases at the matched endpoint and step-held time-averaged accuracy; not a selected best checkpoint",
    "secondary": "worst digit/letter accuracy, active fraction, release throughput, noise, retired clients, completed discarded uploads and unfinished jobs",
    "coverage_requirements": [.25, .5, .75, .9],
    "recommendation": "show all policies and accuracy/coverage trade-offs; flag consistent practical advantages only if all five paired seed differences exceed 2 percentage points; otherwise report overlap/trade-off",
    "no_hindsight_tuning": "all three fixed allocations retained; no best-of-sweep result labelled a prespecified deployable policy",
    "stopping": "finish frozen grid: 200 training runs plus 8 exact placement controls; do not keep changing policies until a preferred method wins",
    "scope": "Gaussian-reference utility and scheduler characterization, not native crypto or a new optimal-policy theorem",
}


def policy_options(policy, cfg):
    expected = math.ceil(cfg.horizon * cfg.buffer_size / cfg.n_clients)
    if policy in ("fixed_expected", CONTROL):
        return {"arm": "client_fixed_mean", "fixed_planned_charges": expected,
                "fixed_noise_location": "committee" if policy == CONTROL else "client"}
    if policy == "fixed_double":
        return {"arm": "client_fixed_mean", "fixed_planned_charges": min(2 * expected, cfg.horizon)}
    if policy == "fixed_horizon":
        return {"arm": "client_fixed_mean", "fixed_planned_charges": cfg.horizon}
    if policy in ("upload_forecast", "buffer_forecast"):
        return {"arm": "client_forecast" if policy == "upload_forecast" else "committee_forecast"}
    raise ValueError("unknown policy")


def training_grid():
    grid = [(setup, policy, seed) for setup in SETUPS for seed in SEEDS for policy in POLICIES]
    return grid + [(setup, CONTROL, SEEDS[0]) for setup in SETUPS]


def job_name(setup, policy, seed):
    return f"{setup}__{policy}__seed{seed}"


def fingerprint():
    return hashlib.sha256((source_fingerprint() + file_hash(Path(__file__))).encode()).hexdigest()


def trace_digest(trace):
    digest = hashlib.sha256()
    for array in (trace.latency_rates, trace.latency_draws, trace.inclusion_uniforms):
        digest.update(array.tobytes())
    return digest.hexdigest()


def reference_deadline(cfg, trace):
    """Offline evaluation reference only; never an input to the live policy."""
    params = torch.zeros(1)
    scheduler = InFlightScheduler(params, cfg.buffer_size, trace.latency_draws, trace.inclusion_uniforms)
    for release in range(1, cfg.horizon+1):
        buffer = scheduler.next_buffer()
        if len(buffer.jobs) != cfg.buffer_size:
            raise AssertionError("incomplete reference buffer")
        scheduler.finish_buffer(params, release, restart=release < cfg.horizon)
    return scheduler.now


def run_one(args):
    torch.set_num_threads(1)
    setup = SETUPS[args.setup]
    cfg = replace(PolicyStudyConfig(seed=args.seed), buffer_size=setup["K"], epsilon=setup["epsilon"])
    options = policy_options(args.policy, cfg)
    result_path = args.output_dir / (job_name(args.setup, args.policy, args.seed) + ".json")
    source = fingerprint()
    hashes = {name: file_hash(args.data_dir / name) for name in FILES}
    split = split_writers(writer_ids(args.data_dir), cfg.n_clients, 200)
    if result_path.exists():
        old = json.loads(result_path.read_text())
        if (old["source_sha256"] != source or old["data_sha256"] != hashes
                or old["protocol"] != PROTOCOL or old["writer_split_sha256"] != split.fingerprint()
                or old["policy_options"] != options or old["config"] != asdict(cfg)):
            raise ValueError("existing result has different source, data, setup or policy")
        audit_policy_study(old)
        print("SKIP", result_path.name, flush=True)
        return result_path
    trace = make_trace(args.seed, setup["std"], cfg)
    # Filename contains K and epsilon because grids share an output directory.
    trace_dir = args.output_dir / ("traces_" + args.setup)
    trace_dir.mkdir(exist_ok=True)
    trace_name = save_trace(trace_dir, trace, setup["std"], args.seed)
    external, metadata = load_pilot(args.data_dir, split, batch_size=32, seed=args.seed)
    loaders, validation, _, _ = external
    counts = loader_class_counts(loaders)
    order = assignment_order(counts, trace.latency_rates, setup["assignment"], args.seed)
    started = time.perf_counter()
    print("START", result_path.name, json.dumps(options), flush=True)
    run = run_policy_study(cfg, loaders=[loaders[int(i)] for i in order], validation=validation,
        trace=trace, ema_decay=.9, **options,
        progress=lambda r: print(f"  release {r['release']}: raw={100*r['accuracy']:.2f}% "
            f"EMA={100*r['ema_accuracy']:.2f}% sigma/C={r['sigma_over_C']:.3f} "
            f"retired={r['retired_count']} time={r['time']:.3f}", flush=True))
    if hashes != {name: file_hash(args.data_dir / name) for name in FILES}:
        raise ValueError("data cache changed during training")
    run.update({"policy": args.policy, "policy_options": options, "setup": args.setup,
                "setup_parameters": setup, "protocol": PROTOCOL, "seed": args.seed,
                "source_sha256": source, "data_sha256": hashes, **metadata,
                "assigned_writer_order_sha256": hashlib.sha256(order.astype('<i8').tobytes()).hexdigest(),
                "device_to_writer_index": order.tolist(), "offline_device_class_counts": counts[order].tolist(),
                "validation_class_counts": np.bincount(validation.dataset.tensors[1].numpy(), minlength=62).tolist(),
                "trace_sha256": trace_digest(trace), "trace_file": str(trace_dir.name + "/" + trace_name),
                "comparison_deadline": reference_deadline(cfg, trace),
                "runtime_seconds": time.perf_counter() - started, "test_writers_accessed": False,
                "execution_environment": {"python": platform.python_version(), "torch": torch.__version__,
                                          "platform": platform.platform()}})
    run["audit"] = audit_policy_study(run)
    _atomic_json(result_path, run)
    print(f"DONE {result_path.name}: {run['successful_releases']} releases; "
          f"runtime={run['runtime_seconds']:.1f}s", flush=True)
    return result_path


def scheduler_case(spec):
    std, K, epsilon, seed = spec
    cfg = replace(PolicyStudyConfig(seed=seed), buffer_size=K, epsilon=epsilon)
    trace = make_trace(seed, std, cfg)
    deadline = reference_deadline(cfg, trace)
    rows = []
    fixed = None
    for policy in (*POLICIES, CONTROL):
        p = run_policy_study(cfg, loaders=[None]*cfg.n_clients, validation=None,
            trace=trace, schedule_only=True, **policy_options(policy, cfg))
        audit = audit_policy_study(p)
        if policy == "fixed_expected":
            fixed = p
        if policy == CONTROL:
            assert_placement_control(fixed, p, training=False)
            continue
        last = p["releases"][-1] if p["releases"] else None
        timely = [r for r in p["releases"] if r["time"] <= deadline]
        counts = np.asarray(p["per_client_charges"])
        rows.append({"std": std, "K": K, "epsilon": epsilon, "seed": seed, "policy": policy,
            "releases": p["successful_releases"], "end_time": last["time"] if last else None,
            "retired": len(p["retired_at_stop"]), "active_fraction": 1-len(p["retired_at_stop"])/cfg.n_clients,
            "unique_charged_clients": int(np.count_nonzero(counts)),
            "charges_p50": float(np.median(counts)), "charges_p95": float(np.quantile(counts,.95)),
            "mean_sigma_over_C": float(np.mean([r["sigma_over_C"] for r in p["releases"]])) if last else None,
            "discarded_completed_uploads": audit["completed_unused_uploads"],
            "unfinished_jobs": audit["unfinished_jobs"], "max_reference_epsilon": audit["max_reference_epsilon"],
            "placement_control_exact": True,
            "comparison_deadline": deadline, "releases_by_deadline": len(timely),
            "active_fraction_by_deadline": 1-timely[-1]["retired_count"]/cfg.n_clients if timely else 1.,
            "release_times": [r["time"] for r in p["releases"]],
            "noise_curve": [r["sigma_over_C"] for r in p["releases"]],
            "retired_curve": [r["retired_count"] for r in p["releases"]]})
    return rows


def assert_placement_control(fixed, control, *, training=True):
    audit_policy_study(fixed); audit_policy_study(control)
    for field in ("config", "initial_model_sha256", "final_model_sha256", "per_client_charges",
                  "per_client_rdp_spent", "retired_at_stop", "successful_releases", "jobs_started",
                  "jobs_completed", "jobs_cancelled", "unfinished_upload_ids"):
        if fixed[field] != control[field]:
            raise AssertionError("fixed placement changed " + field)
    if len(fixed["releases"]) != len(control["releases"]):
        raise AssertionError("fixed placement changed release count")
    if json.dumps(fixed["releases"], sort_keys=True) != json.dumps(control["releases"], sort_keys=True):
        raise AssertionError("fixed placement changed a release, noise, accuracy or retirement")
    if training and fixed["ema"] != control["ema"]:
        raise AssertionError("fixed placement changed EMA")
    return True


def run_scheduler_sweep(args):
    from concurrent.futures import ProcessPoolExecutor
    specs = list(itertools.product((0., .75, 1.5), (50, 200, 500), (8., 10., 16.), range(4, 20)))
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for i, result in enumerate(pool.map(scheduler_case, specs), 1):
            rows.extend(result)
            if i == 1 or i % 16 == 0 or i == len(specs):
                print(f"SCHEDULER {i}/{len(specs)} paired trace setups", flush=True)
    report = {"protocol": PROTOCOL, "source_sha256": fingerprint(), "scope": "no local training; no accuracy claims",
              "trace_setups": len(specs), "placement_controls_verified": len(specs), "rows": rows}
    _atomic_json(args.output_dir / "scheduler_summary.json", report)
    return report


def child(args, setting):
    setup, policy, seed = setting
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--setup", setup,
               "--policy", policy, "--seed", str(seed), "--data-dir", str(args.data_dir),
               "--output-dir", str(args.output_dir)]
    print("LAUNCH", job_name(*setting), flush=True)
    with (args.output_dir / (job_name(*setting) + ".log")).open("a") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0"))
    return args.output_dir / (job_name(*setting) + ".json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--scheduler", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--setup", choices=SETUPS, default="independent")
    parser.add_argument("--policy", choices=(*POLICIES, CONTROL), default="fixed_expected")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data"/"federated_emnist")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 12 or args.seed < 0 or sum((args.all,args.scheduler,args.dry_run)) > 1:
        parser.error("jobs must be 1..12; seed nonnegative; select one execution mode")
    if args.dry_run:
        print(json.dumps(PROTOCOL | {"training_grid": training_grid()}, indent=2)); return
    args.data_dir, args.output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(args.output_dir/"protocol.json", PROTOCOL)
    if args.scheduler:
        run_scheduler_sweep(args)
    elif args.all:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda setting: child(args,setting), training_grid()))
        print("ALL 208 TRAINING RUNS COMPLETE", flush=True)
    else:
        run_one(args)


if __name__ == "__main__":
    main()

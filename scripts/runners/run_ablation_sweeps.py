"""EMNIST sweeps over the privacy cap, the sampling rate and the population size.

Each sweep changes one public parameter of the main EMNIST setting (Table 4:
severe disparity, K=200, T=100, accountant v2) and keeps every training
choice, including clipping and learning rates tuned at the default point:

  eps   epsilon_max in {1, 2, 4, 6, 8, 10, 16, 32} at q=0.5, n=1000
  q     sampling rate in {0.1, 0.2, 0.3, 0.5, 0.7, 1} at epsilon_max=10, n=1000
  n     clients in {500, 1000, 1500, 2000, 2800} at epsilon_max=10, q=0.5,
        with K and T fixed, so each client's expected count TK/n falls as n grows
        (and, with more jobs in flight per buffer, the staleness rises)
  nK    the same n with K = n/5, so each client's expected count (20) and
        the staleness stay fixed and only the clients per buffer grow

Arms (as in Table 4):

  noiseless        clipping and quantisation only, no caps (q and n sweeps)
  population       population calibration for TK/n charges, never checks a client
  pace_fixed       fixed noise for 2TK/n planned charges, caps enforced
  pace_recal       ledger recalibration (capacity_public), caps enforced

At every point the RDP order is the integer alpha in [2, 64] that minimises
pace_fixed's multiplier, a public choice made before training (alpha = 3 at the
default point, as in the paper); every arm of that point uses that order.

The eps and q sweeps use the paper's writer split (the default point reproduces
Table 4). The n sweep needs more training writers than that split leaves, so
it fixes 200 validation and 400 test writers at the end of the same seeded
permutation and takes the first n writers for training; every n is scored on
the same test writers.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from functools import lru_cache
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

from asyncddp.federated_emnist import FILES, WriterSplit, file_hash, load_pilot, split_writers, writer_ids
from asyncddp.policy_suitability import (ACCOUNTANTS, PolicyStudyConfig, PublicHistoryBudget,
                                         assignment_order, audit_policy_study, rdp_to_dp_offset,
                                         run_policy_study)
from asyncddp.reference_training import DeviceClientRunner, DeviceEvaluator
from run_policy_suitability import loader_class_counts, make_trace, save_trace
from run_policy_characterization import reference_deadline, trace_digest
from run_g3_study import _atomic_json
from run_local_trust_ablation import SCENARIOS, SEEDS
from run_capacity_policy import CAPACITY_PUBLIC, TestScoringEvaluator, load_test_writers, fingerprint as base_fingerprint

SWEEPS = {
    "eps": (1., 2., 4., 6., 8., 10., 16., 32.),
    "q": (.1, .2, .3, .5, .7, 1.),
    "n": (500, 1000, 1500, 2000, 2800),
    "nK": (500, 1000, 1500, 2000, 2800),
}
DEFAULT = {"eps": 10., "q": .5, "n": 1000}
ARMS = ("noiseless", "population", "pace_fixed", "pace_recal")
SWEEP_ARMS = {"eps": ("population", "pace_fixed", "pace_recal"), "q": ARMS, "n": ARMS, "nK": ARMS}
SCENARIO = "severe"
MODEL_DIMENSION = 45054
N_SWEEP_VALIDATION, N_SWEEP_TEST = 200, 400
PROTOCOL = {
    "version": 2,
    "amended": "2026-11-12: version 2 adds the nK sweep (K = n/5, so each client's expected count and the staleness stay fixed); earlier sweeps unchanged",
    "frozen_on": "2026-11-12 Europe/Paris",
    "question": "how accuracy and violations change with epsilon_max, q and n",
    "base_config": asdict(replace(PolicyStudyConfig(), **ACCOUNTANTS["v2"])),
    "sweeps": {k: list(v) for k, v in SWEEPS.items()},
    "arms": {
        "noiseless": "clipping and quantisation only, no noise, no caps",
        "population": "noise for ceil(TK/n) charges, no caps",
        "pace_fixed": "noise for ceil(2TK/n) planned charges, caps enforced",
        "pace_recal": "committee_capacity, capacity_public, start at ceil(2TK/n)",
    },
    "alpha": "integer in [2,64] minimising pace_fixed's multiplier at the point",
    "scenario": SCENARIO,
    "seeds": list(SEEDS),
    "n_sweep_split": f"first n writers train; last {N_SWEEP_TEST} test, {N_SWEEP_VALIDATION} before them validation",
    "training": "same CNN/local SGD/server momentum and hyperparameters as Table 4; EMA .9",
}


def grid(sweeps=tuple(SWEEPS), seeds=SEEDS):
    # The q sweep's default point repeats the eps sweep's except for its noiseless arm.
    return [dict(sweep=s, value=v, arm=a, seed=i)
            for s in sweeps for v in SWEEPS[s] for a in SWEEP_ARMS[s] for i in seeds
            if not (s == "q" and v == DEFAULT["q"] and a != "noiseless")]


def job_name(spec):
    value = f"{spec['value']:g}"
    return f"{spec['sweep']}{value}__{spec['arm']}__seed{spec['seed']}"


def point(spec):
    sweep = "n" if spec["sweep"] == "nK" else spec["sweep"]
    values = dict(DEFAULT, **{sweep: spec["value"]})
    n = int(values["n"])
    return values["eps"], values["q"], n, (n // 5 if spec["sweep"] == "nK" else 200)


def planned_counts(cfg):
    planned = min(cfg.horizon, math.ceil(2*cfg.horizon*cfg.buffer_size/cfg.n_clients))
    mean = min(cfg.horizon, math.ceil(cfg.horizon*cfg.buffer_size/cfg.n_clients))
    return planned, mean


@lru_cache(maxsize=None)
def best_alpha(eps, q, n, k=200):
    best = None
    for alpha in range(2, 65):
        if eps <= rdp_to_dp_offset(ACCOUNTANTS["v2"]["delta"], alpha, ACCOUNTANTS["v2"]["rdp_conversion"]) + 1e-6:
            continue
        cfg = replace(PolicyStudyConfig(), **ACCOUNTANTS["v2"], alpha=alpha, epsilon=eps, q=q, n_clients=n, buffer_size=k)
        budget = PublicHistoryBudget(cfg, MODEL_DIMENSION)
        sigma = budget.min_noise(budget.limit / planned_counts(cfg)[0])
        if best is None or sigma < best[0] - 1e-12:
            best = (sigma, alpha)
    return best[1]


def config_options(spec):
    eps, q, n, k = point(spec)
    cfg = replace(PolicyStudyConfig(seed=spec["seed"]), **ACCOUNTANTS["v2"],
                  alpha=best_alpha(eps, q, n, k), epsilon=eps, q=q, n_clients=n, buffer_size=k)
    planned, mean = planned_counts(cfg)
    arm = spec["arm"]
    if arm == "pace_recal":
        return cfg, {"arm": "committee_capacity",
                     "capacity_policy": dict(CAPACITY_PUBLIC, start_planned_charges=planned)}
    options = {"arm": "client_fixed_mean", "fixed_planned_charges": planned,
               "fixed_noise_location": "committee"}
    if arm == "noiseless":
        options.update(enforce_caps=False, noise_free=True)
    elif arm == "population":
        options.update(enforce_caps=False, fixed_planned_charges=mean)
    return cfg, options


def make_split(directory, spec, n):
    writers = writer_ids(directory)
    if spec["sweep"] not in ("n", "nK"):
        return split_writers(writers, n, 200), None
    ordered = np.random.default_rng(20261009).permutation(sorted(writers)).tolist()
    test = tuple(ordered[-N_SWEEP_TEST:])
    validation = tuple(ordered[-N_SWEEP_TEST-N_SWEEP_VALIDATION:-N_SWEEP_TEST])
    if n > len(ordered) - N_SWEEP_TEST - N_SWEEP_VALIDATION:
        raise ValueError("not enough writers for this n")
    train = tuple(ordered[:n])
    unused = tuple(ordered[n:-N_SWEEP_TEST-N_SWEEP_VALIDATION])
    # load_pilot requires the split to cover every writer; unused writers are never read.
    return WriterSplit(train, validation, unused + test, 20261009), WriterSplit(train, validation, test, 20261009)


def fingerprint():
    import hashlib
    digest = hashlib.sha256(base_fingerprint().encode())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def run_one(args, spec):
    torch.set_num_threads(args.threads)
    cfg, options = config_options(spec)
    if args.horizon is not None:
        cfg = replace(cfg, horizon=args.horizon)
        if "fixed_planned_charges" in options:
            options["fixed_planned_charges"] = min(cfg.horizon, options["fixed_planned_charges"])
        if "capacity_policy" in options:
            options["capacity_policy"]["warmup_releases"] = min(options["capacity_policy"]["warmup_releases"], cfg.horizon - 1)
            options["capacity_policy"]["start_planned_charges"] = min(options["capacity_policy"]["start_planned_charges"], cfg.horizon)
    source = fingerprint()
    path = args.output_dir/(job_name(spec)+".json")
    data_hashes = {name: file_hash(args.data_dir/name) for name in FILES}
    split, scoring = make_split(args.data_dir, spec, cfg.n_clients)
    split_digest = split.fingerprint()
    if path.exists():
        old = json.loads(path.read_text())
        for key, value in (("source_sha256", source), ("protocol", PROTOCOL), ("spec", spec),
                           ("data_sha256", data_hashes), ("config", asdict(cfg)),
                           ("writer_split_sha256", split_digest), ("policy_options", options)):
            if old[key] != value:
                raise ValueError("cannot resume a changed experiment: "+key)
        print("SKIP", path.name, flush=True)
        return path
    std = SCENARIOS[SCENARIO]["std"]
    trace = make_trace(spec["seed"], std, cfg)
    trace_dir = args.output_dir/f"traces_{SCENARIO}_n{cfg.n_clients}_K{cfg.buffer_size}_q{cfg.q:g}"
    trace_dir.mkdir(exist_ok=True)
    trace_name = save_trace(trace_dir, trace, std, cfg.seed)
    external, metadata = load_pilot(args.data_dir, split, seed=cfg.seed)
    loaders, validation, _, _ = external
    order = assignment_order(loader_class_counts(loaders), trace.latency_rates, "independent", cfg.seed)
    loaders = [loaders[int(i)] for i in order]
    if metadata.pop("writer_split_sha256", split_digest) != split_digest:
        raise AssertionError("loader split differs from the hashed split")
    test_loader, test_writers, test_examples = load_test_writers(args.data_dir, scoring or split)
    evaluator = TestScoringEvaluator(DeviceEvaluator(args.device), test_loader)
    started = time.perf_counter()
    print("START", path.name, f"alpha={cfg.alpha}", json.dumps(options), flush=True)
    payload = run_policy_study(cfg, loaders=loaders, validation=validation, trace=trace,
        **options, ema_decay=.9, client_runner=DeviceClientRunner(args.device), evaluator=evaluator,
        progress=lambda r: print(f"release={r['release']} EMA={100*r['ema_accuracy']:.2f}% "
            f"sigma/C={r['sigma_over_C']:.4f} retired={r['retired_count']} "
            f"max_eps={r['max_reference_epsilon']:.2f} elapsed={time.perf_counter()-started:.1f}s", flush=True))
    tertiles = np.empty(cfg.n_clients, dtype=int)
    for group, clients in enumerate(np.array_split(np.argsort(trace.latency_rates, kind="stable"), 3)):
        tertiles[clients] = group
    payload.update(spec=spec, protocol=PROTOCOL, setup=SCENARIO, scenario=SCENARIO, policy=spec["arm"],
        seed=cfg.seed, policy_options=options, source_sha256=source, data_sha256=data_hashes,
        writer_split_sha256=split_digest, **metadata, training_device=args.device, torch_threads=args.threads,
        execution_environment={"python": platform.python_version(), "torch": torch.__version__,
                               "numpy": np.__version__, "platform": platform.platform()},
        device_to_writer_index=np.asarray(order).tolist(), latency_tertile_by_client=tertiles.tolist(),
        trace_sha256=trace_digest(trace), trace_file=trace_dir.name+"/"+trace_name,
        comparison_deadline=reference_deadline(cfg, trace), runtime_seconds=time.perf_counter()-started,
        test_writers_accessed=True, test_writers_with_examples=test_writers, test_examples=test_examples)
    if len(evaluator.ema_test) != len(payload["releases"]):
        raise AssertionError("one test score per release expected")
    for row, accuracy in zip(payload["releases"], evaluator.ema_test):
        row["ema_test_accuracy"] = accuracy
    payload["audit"] = audit_policy_study(payload)
    _atomic_json(path, payload)
    print("DONE", path.name, f"seconds={payload['runtime_seconds']:.1f}", flush=True)
    return path


def child(args, spec, index):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--case", str(index),
               "--sweeps", ",".join(args.sweeps), "--seeds", ",".join(map(str, args.seeds)),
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
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data"/"federated_emnist")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizon", type=int, help="smoke test only: shorten T for --case")
    parser.add_argument("--sweeps", type=lambda t: tuple(t.split(",")), default=tuple(SWEEPS))
    parser.add_argument("--seeds", type=lambda t: tuple(int(x) for x in t.split(",")), default=SEEDS)
    args = parser.parse_args()
    if not set(args.sweeps) <= set(SWEEPS) or not set(args.seeds) <= set(SEEDS):
        parser.error("unknown sweep or seed")
    specs = grid(args.sweeps, args.seeds)
    # Seed-major order, so a partial run still covers every point with some seeds.
    order = sorted(range(len(specs)), key=lambda i: (specs[i]["seed"], i))
    if args.dry_run:
        rows = []
        for spec in specs:
            cfg, options = config_options(spec)
            rows.append(dict(spec, alpha=cfg.alpha, options=options))
        print(json.dumps({"runs": len(specs), "grid": rows}, indent=1))
        return
    args.output_dir = args.output_dir.resolve(); args.data_dir = args.data_dir.resolve()
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.case is not None:
        run_one(args, specs[args.case]); return
    manifest = {"protocol": PROTOCOL, "sweeps": list(args.sweeps), "seeds": list(args.seeds),
                "grid": specs, "runs": len(specs), "source_sha256": fingerprint(),
                "training_device": args.device, "threads": args.threads}
    destination = args.output_dir/"manifest.json"
    if destination.exists() and json.loads(destination.read_text()) != manifest:
        raise ValueError("existing manifest differs; use a fresh directory")
    _atomic_json(destination, manifest)
    failed = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(child, args, specs[i], i): i for i in order}
        for completed, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except subprocess.CalledProcessError as error:
                failed += 1
                print("FAILED", job_name(specs[futures[future]]), error, flush=True)
            print(f"COMPLETE {completed}/{len(specs)} failed={failed}", flush=True)
    print("ALL", len(specs), "RUNS DONE, failed", failed, flush=True)


if __name__ == "__main__":
    main()

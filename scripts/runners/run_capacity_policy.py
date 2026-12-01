"""EMNIST study of ledger-dependent noise calibration against fixed counts.

Same training, writers, speed traces and seeds as run_reference_baselines.py.
Arms, all with per-client caps enforced and committee noise:

  fixed40      the paper's fixed policy, noise for 2TK/n = 40 planned charges
  fixed22      fixed noise for ceil(1.1 TK/n) = 22 planned charges, the
               smallest count whose total capacity n*N covers 1.1 K T
  capacity     starts at fixed40; after 10 releases the committee sets the
               smallest constant multiplier whose pool capacity, from every
               client's remaining budget, covers 1.1 K (releases left), and
               raises it only if capacity later falls short
  fixed25, fixed28  fixed noise for 25 and 28 planned charges: the counts a
               schedule-only sweep found to finish with (28) and without (25)
               churn, added to test whether some fixed count matches capacity_public
  capacity_public  as capacity, but the pool omits clients presumed gone from
               public history (no charge for max(10, 1/forecast rate) releases)
               instead of knowing who departed
  weighted     constant noise for 40 planned charges; at each release the
               committee scales every buffered update by a weight in [0.1, 2]
               read from that client's ledger forecast and charges cost(sigma/w)

Scenarios are the three speed regimes, each also with churn: 30% of clients,
a seeded public set, leave for good once release 50 has opened. The fixed
counts cannot react to churn; the capacity policy reads it from the ledgers.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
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
from torch.utils.data import DataLoader, TensorDataset

from asyncddp.federated_emnist import FILES, file_hash, load_pilot, split_writers, writer_ids
from asyncddp.policy_suitability import ACCOUNTANTS, PolicyStudyConfig, assignment_order, audit_policy_study, run_policy_study
from asyncddp.reference_training import DeviceClientRunner, DeviceEvaluator
from run_policy_suitability import loader_class_counts, make_trace, save_trace
from run_policy_characterization import reference_deadline, trace_digest
from run_g3_study import _atomic_json
from run_local_trust_ablation import SCENARIOS, SEEDS

SPEEDS = ("severe", "moderate", "equal")
CHURN = {"fraction": .3, "release": 50}
SETUPS = SPEEDS + tuple(speed + "_churn" for speed in SPEEDS)
ARMS = ("fixed40", "fixed22", "capacity", "weighted", "capacity_public", "fixed25", "fixed28",
        "fixed17", "fixed20", "fixed23")
HELD_OUT_SEEDS = (19, 20, 21, 22, 23)
CAPACITY = {"start_planned_charges": 40, "warmup_releases": 10, "margin": 1.1}
CAPACITY_PUBLIC = dict(CAPACITY, inactivity_factor=1.)
WEIGHTS = {"planned_charges": 40, "min_weight": .1, "max_weight": 2.}
PROTOCOL = {
    "version": 8,
    "frozen_on": "2026-11-02 Europe/Paris",
    "question": "does a ledger-dependent multiplier beat fixed planned counts, with and without churn",
    "base_config": asdict(PolicyStudyConfig()),
    "speeds": {name: SCENARIOS[name] for name in SPEEDS},
    "churn": CHURN,
    "seeds": list(SEEDS),
    "arms": {
        "fixed40": "fixed policy, 2TK/n = 40 planned charges, caps enforced",
        "fixed22": "fixed policy, ceil(1.1 TK/n) = 22 planned charges, caps enforced",
        "capacity": "committee_capacity " + json.dumps(CAPACITY, sort_keys=True),
        "weighted": "committee_weighted " + json.dumps(WEIGHTS, sort_keys=True),
        "capacity_public": "committee_capacity " + json.dumps(CAPACITY_PUBLIC, sort_keys=True),
        "fixed25": "fixed policy, 25 planned charges, caps enforced",
        "fixed28": "fixed policy, 28 planned charges, caps enforced",
        "fixed17": "fixed policy, 17 planned charges, caps enforced",
        "fixed20": "fixed policy, 20 planned charges, caps enforced",
        "fixed23": "fixed policy, 23 planned charges, caps enforced",
    },
    "amended": "2026-11-02: weighted arm added (version 2); capacity_public added (version 3),"
               " since capacity's pool knows departures by oracle; earlier arms unchanged;"
               " 2026-11-03: fixed25/fixed28 added (version 4), and held-out seeds 19-23"
               " for fixed40, fixed28 and capacity_public with every policy parameter frozen;"
               " version 5: --variance-ratio M/h_min reruns the frozen arms with the honest-floor"
               " variance of a live committee (4/3 at m=8,f_p=d_p=1; 10/7 at m=10,f_p=1,d_p=2);"
               " ledgers still credit only the reference scale;"
               " version 6: --test-eval reruns frozen arms unchanged and also scores the EMA model"
               " on the official test portions of the held-out test writers after every release;"
               " no policy, parameter or checkpoint is chosen from it;"
               " 2026-11-04: version 7 adds --accountant v2: the RDP-to-DP conversion of Canonne-Kamath-Steinke (Prop. 12) and the filter at delta 7.9e-6, so delta_comp <= 1e-5; v1 (default) is the frozen accountant; schedules and charge counts are unchanged, only the multipliers they map to;"
               " 2026-11-10: version 8 adds fixed17/fixed20/fixed23 (smaller counts that let fast clients"
               " retire earlier, to locate EMNIST's best count); earlier arms unchanged",
    "endpoints": "common release count and the policy-independent public deadline",
    "training": "same CNN/local SGD/server momentum; EMA .9 validation-only",
    "data": "official EMNIST-62: same 1000 training writers and 200 validation writers; split seed 20261009; test writers untouched",
}


def training_grid(arms=ARMS, setups=SETUPS, seeds=SEEDS):
    return [dict(scenario=setup, arm=arm, seed=seed)
            for setup in setups for arm in arms for seed in seeds]


def job_name(spec):
    return f"{spec['scenario']}__{spec['arm']}__seed{spec['seed']}"


def config_options(spec, variance_ratio=1., accountant="v1"):
    speed = spec["scenario"].removesuffix("_churn")
    cfg = replace(PolicyStudyConfig(seed=spec["seed"]),
                  **{k: v for k, v in SCENARIOS[speed].items() if k != "std"}, **ACCOUNTANTS[accountant])
    if spec["arm"] == "capacity":
        options = {"arm": "committee_capacity", "capacity_policy": dict(CAPACITY)}
    elif spec["arm"] == "capacity_public":
        options = {"arm": "committee_capacity", "capacity_policy": dict(CAPACITY_PUBLIC)}
    elif spec["arm"] == "weighted":
        options = {"arm": "committee_weighted", "weight_policy": dict(WEIGHTS)}
    else:
        planned = {"fixed40": math.ceil(2*cfg.horizon*cfg.buffer_size/cfg.n_clients),
                   "fixed22": math.ceil(1.1*cfg.horizon*cfg.buffer_size/cfg.n_clients),
                   "fixed25": 25, "fixed28": 28, "fixed17": 17, "fixed20": 20, "fixed23": 23}[spec["arm"]]
        options = {"arm": "client_fixed_mean", "fixed_planned_charges": min(cfg.horizon, planned),
                   "fixed_noise_location": "committee"}
    if spec["scenario"].endswith("_churn"):
        options["departures"] = dict(CHURN)
    if variance_ratio != 1:
        options["noise_variance_inflation"] = variance_ratio
    if variance_ratio < 1:  # fixed count accounted with PLD instead of the fixed-order filter
        options["pld_fixed_count"] = True
    return cfg, speed, options


class TestScoringEvaluator:
    """Validation as before; the EMA model (second call per release) is also scored on test writers."""

    def __init__(self, base, test):
        self.base, self.test, self.calls, self.ema_test = base, test, 0, []

    def __call__(self, model, loader):
        result = self.base(model, loader)
        self.calls += 1
        if self.calls % 2 == 0:
            # Test loading must not change the training random stream either.
            with torch.random.fork_rng(devices=[]):
                self.ema_test.append(self.base(model, self.test)[0])
        return result


def load_test_writers(directory, split):
    """Official test portions of the held-out test writers; writers with none are skipped."""
    import h5py
    images, targets = [], []
    with h5py.File(directory/FILES[1], "r") as source:
        for writer in split.test:
            group = source["examples"][writer]
            labels = np.asarray(group["label"])
            if len(labels) == 0:
                continue
            images.append(torch.from_numpy(np.asarray(group["pixels"], dtype=np.float32)).unsqueeze(1))
            targets.append(torch.from_numpy(labels.astype(np.int64)))
    dataset = TensorDataset(torch.cat(images), torch.cat(targets))
    return DataLoader(dataset, batch_size=256), len(images), len(dataset)


def fingerprint():
    paths = sorted((ROOT/"asyncddp").rglob("*.py")) + [Path(__file__)]
    paths += [Path(__file__).with_name(n) for n in (
        "run_policy_suitability.py", "run_policy_characterization.py", "run_g3_study.py",
        "run_local_trust_ablation.py")]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def run_one(args, spec):
    torch.set_num_threads(args.threads)
    cfg, speed, options = config_options(spec, args.variance_ratio, args.accountant)
    if args.horizon is not None:
        cfg = replace(cfg, horizon=args.horizon)
        if "fixed_planned_charges" in options:
            options["fixed_planned_charges"] = min(cfg.horizon, options["fixed_planned_charges"])
        if "departures" in options:
            options["departures"]["release"] = min(options["departures"]["release"], cfg.horizon - 1)
        if "weight_policy" in options:
            options["weight_policy"]["planned_charges"] = min(
                options["weight_policy"]["planned_charges"], cfg.horizon)
        if "capacity_policy" in options:
            options["capacity_policy"]["warmup_releases"] = min(
                options["capacity_policy"]["warmup_releases"], cfg.horizon - 1)
            options["capacity_policy"]["start_planned_charges"] = min(
                options["capacity_policy"]["start_planned_charges"], cfg.horizon)
    source = fingerprint()
    path = args.output_dir/(job_name(spec)+".json")
    if args.schedule_only:
        data_hashes, split_digest = None, None
    else:
        data_hashes = {name: file_hash(args.data_dir/name) for name in FILES}
        split = split_writers(writer_ids(args.data_dir), cfg.n_clients, 200)
        split_digest = split.fingerprint()
    if path.exists():
        old = json.loads(path.read_text())
        for key, value in (("source_sha256", source), ("protocol", PROTOCOL),
                           ("spec", spec), ("data_sha256", data_hashes),
                           ("config", asdict(cfg)), ("writer_split_sha256", split_digest),
                           ("policy_options", options)):
            if old[key] != value:
                raise ValueError("cannot resume a changed experiment: "+key)
        audit_policy_study(old)
        print("SKIP", path.name, flush=True)
        return path
    std = SCENARIOS[speed]["std"]
    trace = make_trace(spec["seed"], std, cfg)
    trace_dir = args.output_dir/("traces_"+speed)
    trace_dir.mkdir(exist_ok=True)
    trace_name = save_trace(trace_dir, trace, std, cfg.seed)
    loaders, validation = None, None
    if not args.schedule_only:
        external, metadata = load_pilot(args.data_dir, split, seed=cfg.seed)
        loaders, validation, _, _ = external
        order = assignment_order(loader_class_counts(loaders), trace.latency_rates, "independent", cfg.seed)
        loaders = [loaders[int(i)] for i in order]
        if metadata.pop("writer_split_sha256", split_digest) != split_digest:
            raise AssertionError("loader split differs from the hashed split")
    else:
        metadata, order = {}, np.arange(cfg.n_clients)
        loaders = [None]*cfg.n_clients
    started = time.perf_counter()
    print("START", path.name, json.dumps(options), flush=True)
    extra = {} if args.schedule_only else dict(
        ema_decay=.9, client_runner=DeviceClientRunner(args.device), evaluator=DeviceEvaluator(args.device))
    test_info = {}
    if args.test_eval:
        test_loader, test_writers, test_examples = load_test_writers(args.data_dir, split)
        extra["evaluator"] = TestScoringEvaluator(extra["evaluator"], test_loader)
        test_info = {"test_writers_with_examples": test_writers, "test_examples": test_examples}
    payload = run_policy_study(cfg, loaders=loaders, validation=validation, trace=trace,
        schedule_only=args.schedule_only, **options, **extra,
        progress=lambda r: print(f"release={r['release']} EMA={100*r['ema_accuracy']:.2f}% "
            f"sigma/C={r['sigma_over_C']:.4f} retired={r['retired_count']} "
            f"max_eps={r['max_reference_epsilon']:.2f} time={r['time']:.4f} "
            f"elapsed={time.perf_counter()-started:.1f}s", flush=True))
    tertiles = np.empty(cfg.n_clients, dtype=int)
    for group, clients in enumerate(np.array_split(np.argsort(trace.latency_rates, kind="stable"), 3)):
        tertiles[clients] = group
    payload.update(spec=spec, protocol=PROTOCOL, setup=speed, scenario=spec["scenario"],
        baseline_arm=spec["arm"], policy=spec["arm"], seed=cfg.seed, policy_options=options,
        source_sha256=source, data_sha256=data_hashes, writer_split_sha256=split_digest,
        **metadata, training_device=args.device, torch_threads=args.threads,
        execution_environment={"python": platform.python_version(), "torch": torch.__version__,
                               "numpy": np.__version__, "platform": platform.platform()},
        device_to_writer_index=np.asarray(order).tolist(),
        latency_tertile_by_client=tertiles.tolist(), trace_sha256=trace_digest(trace),
        trace_file=trace_dir.name+"/"+trace_name, comparison_deadline=reference_deadline(cfg, trace),
        runtime_seconds=time.perf_counter()-started, test_writers_accessed=args.test_eval, **test_info)
    if args.test_eval:
        if len(extra["evaluator"].ema_test) != len(payload["releases"]):
            raise AssertionError("one test score per release expected")
        for row, accuracy in zip(payload["releases"], extra["evaluator"].ema_test):
            row["ema_test_accuracy"] = accuracy
    payload["audit"] = audit_policy_study(payload)
    _atomic_json(path, payload)
    print("DONE", path.name, f"seconds={payload['runtime_seconds']:.1f}", flush=True)
    return path


def child(args, spec):
    index = training_grid(args.arms, args.setups, args.seeds).index(spec)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--case", str(index),
               "--arms", ",".join(args.arms), "--setups", ",".join(args.setups),
               "--seeds", ",".join(map(str, args.seeds)), "--variance-ratio", args.variance_ratio_text, "--accountant", args.accountant,
               *(["--test-eval"] if args.test_eval else []),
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
    parser.add_argument("--schedule-only", action="store_true",
                        help="schedules, charges and multipliers without training (no accuracy)")
    parser.add_argument("--arms", type=lambda text: tuple(text.split(",")), default=ARMS)
    parser.add_argument("--setups", type=lambda text: tuple(text.split(",")), default=SETUPS)
    parser.add_argument("--seeds", type=lambda text: tuple(int(x) for x in text.split(",")), default=SEEDS)
    parser.add_argument("--test-eval", action="store_true",
                        help="also score the EMA model on held-out test writers (final evaluation only)")
    parser.add_argument("--accountant", choices=sorted(ACCOUNTANTS), default="v1",
                        help="v1: frozen accountant; v2: tighter RDP conversion, filter at delta 7.9e-6")
    parser.add_argument("--variance-ratio", dest="variance_ratio_text", default="1",
                        help="honest-floor variance factor m/h_min, e.g. 4/3")
    args = parser.parse_args()
    try:
        args.variance_ratio = float(Fraction(args.variance_ratio_text))
    except (ValueError, ZeroDivisionError):
        parser.error("variance ratio must be a number or fraction such as 4/3")
    if not 0 < args.variance_ratio <= 4:
        parser.error("variance ratio must lie in (0, 4]")
    if args.variance_ratio < 1 and any(not arm.startswith("fixed") for arm in args.arms):
        parser.error("a variance ratio below one (PLD-accounted count) needs fixed-count arms")
    if not args.arms or any(arm not in ARMS for arm in args.arms) or len(set(args.arms)) != len(args.arms):
        parser.error("arms must be distinct names from: " + ",".join(ARMS))
    if not args.setups or any(s not in SETUPS for s in args.setups) or len(set(args.setups)) != len(args.setups):
        parser.error("setups must be distinct names from: " + ",".join(SETUPS))
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(SEEDS + HELD_OUT_SEEDS):
        parser.error("seeds must be distinct values from the study or held-out seeds")
    grid = training_grid(args.arms, args.setups, args.seeds)
    if not 1 <= args.jobs <= 24 or not 1 <= args.threads <= 4:
        parser.error("use 1..24 workers and 1..4 CPU threads")
    if args.test_eval and args.schedule_only:
        parser.error("--test-eval needs training")
    if args.horizon is not None and args.case is None:
        parser.error("--horizon is a smoke-test option for a single --case")
    if args.dry_run:
        print(json.dumps({"protocol": PROTOCOL, "training_runs": len(grid),
                          "grid": [dict(spec, options=config_options(spec, args.variance_ratio, args.accountant)[2]) for spec in grid]}, indent=2))
        return
    args.output_dir = args.output_dir.resolve(); args.data_dir = args.data_dir.resolve()
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.case is not None:
        if not 0 <= args.case < len(grid): parser.error("case out of range")
        run_one(args, grid[args.case]); return
    if args.schedule_only:
        for spec in grid:
            run_one(args, spec)
        return
    manifest = {"protocol": PROTOCOL, "arms": list(args.arms), "setups": list(args.setups),
                "seeds": list(args.seeds), "grid": grid,
                **({"variance_ratio": args.variance_ratio_text} if args.variance_ratio != 1 else {}),
                **({"test_eval": True} if args.test_eval else {}),
                **({"accountant": args.accountant} if args.accountant != "v1" else {}),
                "training_runs": len(grid), "source_sha256": fingerprint(),
                "training_device": args.device, "threads": args.threads}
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

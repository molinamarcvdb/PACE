"""Paired EMNIST study: when does post-buffer noise planning help learning?"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scipy.stats import spearmanr

from asyncddp.federated_emnist import FILES, file_hash, load_pilot, split_writers, writer_ids
from asyncddp.policy_suitability import (
    ARMS, ASSIGNMENTS, PolicyStudyConfig, assignment_order, audit_policy_study, run_policy_study,
)
from asyncddp.simulator import make_simulation_trace
from run_federated_emnist_pilot import make_config
from run_g3_study import _atomic_json

PROTOCOL = {
    "version": 1, "question": "when does buffer-aware public-history spending improve utility over upload-time noise?",
    "config": asdict(PolicyStudyConfig()), "arms": list(ARMS),
    "client_fixed_mean": "constant shares calibrated to T*K/n expected charges, with per-client cap enforcement",
    "client_fixed_horizon": "constant shares calibrated to T possible charges; conservative no-early-retirement control",
    "client_forecast": "same forecast as committee, worst-pool common scale at job start, immutable shares across stale jobs",
    "committee_forecast": "minimum common scale meeting all completed-buffer clients' forecast allocations",
    "forecast": "(previous charges + 5*K/n)/(successful releases + 5), clipped to at most one appearance per remaining release",
    "client_forecast_retries": "reject a full mixed-age buffer if actual summed variance cannot meet a hard cap; resubmit fresh jobs without charging or opening; optimal regrouping not implemented",
    "cap": "one public, fixed Renyi order alpha=3, common additive budget; no noise ceiling or percentage retirement margin",
    "data": "same 1000 natural EMNIST training writers, 200 disjoint validation writers; test writers untouched",
    "assignments": "independent, continuous digit-heavy-writers-fast rank coupling, reversed coupling",
    "private_histograms": "only offline public-benchmark construction and analysis; never supplied to planner, scheduler or live admission",
    "latencies": "public exogenous device profiles and job traces generated first; no prediction from private data",
    "noise": "continuous Gaussian sum with deterministic quantization sensitivity; honest-contributor inflation held at one",
    "primary": "paired last-ten-release validation accuracy at common release count and common simulated time",
    "secondary": "digit/letter and per-class accuracy, noise, charges, retirements, discarded completed uploads and unfinished work",
    "time_units": "abstract simulated job-duration units, not measured deployment seconds",
    "scope": "utility/placement study, not cryptographic benchmark, optimal-policy claim or a private histogram mechanism",
    "seeds": [1, 2, 3], "latency_log_std": [0., 1.5],
    "grid": "heterogeneous: all three assignments; equal-speed control: independent only",
    "attempt_limit": "2*T, identical across arms; only successful releases spend privacy",
}


def experiment_protocol(arms=ARMS, ema_decay=None):
    protocol = PROTOCOL | {"arms": list(arms)}
    if ema_decay is not None:
        protocol |= {"version": 2, "ema": {
            "decay": ema_decay, "initialization": "initial global model",
            "recurrence": "ema_t = decay*ema_(t-1) + (1-decay)*model_t",
            "feeds_training": False, "update_frequency": "successful releases only",
            "selection": "fixed before rerun; no EMA-decay sweep or validation selection",
            "privacy": "postprocessing of the already-accounted released models",
            "reporting": "raw and EMA accuracy on identical checkpoints; compare after fixed-baseline retirement onset",
        }}
    return protocol


def source_fingerprint():
    digest = hashlib.sha256()
    paths = [path for path in (ROOT / "asyncddp").rglob("*.py") if not path.name.startswith("._")]
    paths += [Path(__file__), Path(__file__).with_name("run_federated_emnist_pilot.py"),
              Path(__file__).with_name("run_g3_study.py")]
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def job_name(arm, assignment, latency_std, seed):
    return f"{assignment}__lat{latency_std:g}__{arm}__seed{seed}"


def make_trace(seed, latency_std, cfg=PolicyStudyConfig()):
    base = make_config("committee", .2, .1, seed, full_buffers=True, noise_model="gaussian_reference")
    base = replace(base, n_clients=cfg.n_clients, buffer_size=cfg.buffer_size,
                   n_selected=max(1, int(cfg.q * cfg.buffer_size)), min_eligible=cfg.buffer_size,
                   n_rounds=2*cfg.horizon, latency_log_std=latency_std)
    return make_simulation_trace(base)


def loader_class_counts(loaders, classes=62):
    counts = []
    for loader in loaders:
        subset = loader.dataset
        labels = subset.dataset.tensors[1][subset.indices].numpy()
        counts.append(np.bincount(labels, minlength=classes))
    return np.asarray(counts)


def save_trace(directory, trace, latency_std, seed):
    """Retain exact platform draws so later audits need not regenerate RNGs."""
    path = directory / f"trace__lat{latency_std:g}__seed{seed}.npz"
    descriptor, temporary = tempfile.mkstemp(prefix=".trace-", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, rates=trace.latency_rates,
                                durations=trace.latency_draws, coins=trace.inclusion_uniforms)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path.name


def run_one(args):
    torch.set_num_threads(1)
    cfg = PolicyStudyConfig(seed=args.seed)
    protocol = experiment_protocol(args.arms, args.ema_decay)
    fingerprint = source_fingerprint()
    hashes = {name: file_hash(args.data_dir / name) for name in FILES}
    split = split_writers(writer_ids(args.data_dir), cfg.n_clients, 200)
    name = job_name(args.arm, args.assignment, args.latency_std, args.seed)
    path = args.output_dir / f"{name}.json"
    if path.exists():
        old = json.loads(path.read_text())
        if (old["source_sha256"] != fingerprint or old["data_sha256"] != hashes
                or old["protocol"] != protocol or old["writer_split_sha256"] != split.fingerprint()):
            raise ValueError("existing result was produced by different source/data/protocol")
        audit_policy_study(old)
        print(f"SKIP {name}", flush=True)
        return old
    # Public traces precede any inspection of benchmark writer labels.
    trace = make_trace(args.seed, args.latency_std, cfg)
    trace_filename = save_trace(args.output_dir, trace, args.latency_std, args.seed)
    external, metadata = load_pilot(args.data_dir, split, batch_size=32, seed=args.seed)
    loaders, validation, _, _ = external
    counts = loader_class_counts(loaders)
    order = assignment_order(counts, trace.latency_rates, args.assignment, args.seed)
    assigned = [loaders[int(index)] for index in order]
    assigned_counts = counts[order]
    digit_fraction = assigned_counts[:, :10].sum(1) / assigned_counts.sum(1)
    correlation = (float(spearmanr(trace.latency_rates, digit_fraction).statistic)
                   if np.ptp(trace.latency_rates) > 0 and np.ptp(digit_fraction) > 0 else None)
    trace_hash = hashlib.sha256()
    for array in (trace.latency_rates, trace.latency_draws, trace.inclusion_uniforms):
        trace_hash.update(array.tobytes())
    print(f"START {name}: public history only; no adaptive noise ceiling", flush=True)
    started = time.perf_counter()
    result = run_policy_study(cfg, args.arm, assigned, validation, trace, ema_decay=args.ema_decay,
        progress=lambda row: print(f"  release {row['release']}: acc={100*row['accuracy']:.2f}% "
            f"sigma/C={row['sigma_over_C']:.3f} retired={row['retired_count']} time={row['time']:.3f}", flush=True))
    if hashes != {name: file_hash(args.data_dir / name) for name in FILES}:
        raise ValueError("data changed while running")
    result.update({"status": "paired_public_history_policy_validation_study",
        "protocol": protocol, "assignment": args.assignment, "latency_log_std": args.latency_std,
        "seed": args.seed, "source_sha256": fingerprint, "data_sha256": hashes, **metadata,
        "device_to_writer_index": order.tolist(),
        "assigned_writer_order_sha256": hashlib.sha256(order.astype('<i8').tobytes()).hexdigest(),
        "public_device_rates": trace.latency_rates.tolist(),
        "offline_device_class_counts": assigned_counts.tolist(),
        "visibility": "private experiment analysis; histograms and inclusion outcomes are not protocol outputs",
        "trace_file": trace_filename,
        "trace_sha256": trace_hash.hexdigest(), "digit_fraction_per_device": digit_fraction.tolist(),
        "device_speed_digit_fraction_spearman": correlation,
        "validation_class_counts": np.bincount(validation.dataset.tensors[1].numpy(), minlength=62).tolist(),
        "runtime_seconds": time.perf_counter() - started,
        "execution_environment": {"python": platform.python_version(), "torch": torch.__version__,
                                  "platform": platform.platform()},
        "test_writers_accessed": False})
    result["audit"] = audit_policy_study(result)
    _atomic_json(path, result)
    print(f"DONE {name}: {result['successful_releases']} releases; "
          f"discarded uploads={result['audit']['completed_unused_uploads']}; "
          f"runtime={result['runtime_seconds']:.1f}s", flush=True)
    return result


def metrics(payload, rows, *, ema=False):
    last = rows[-10:]
    classes = np.asarray([row["ema_per_class_accuracy" if ema else "per_class_accuracy"]
                          for row in last], dtype=float)
    weights = np.asarray(payload["validation_class_counts"])
    def weighted(indices):
        selected = classes[:, indices]
        valid = np.isfinite(selected)
        w = weights[indices][None, :] * valid
        return float(np.sum(np.nan_to_num(selected) * w) / np.sum(w))
    return {"releases": len(rows), "accuracy_last10": float(np.mean(
                [row["ema_accuracy" if ema else "accuracy"] for row in last])),
            "digit_accuracy_last10": weighted(slice(0, 10)),
            "letter_accuracy_last10": weighted(slice(10, None)),
            "balanced_accuracy_last10": float(np.nanmean(classes)),
            "mean_sigma_over_C": float(np.mean([row["sigma_over_C"] for row in rows])),
            "mean_rdp_budget_fraction": rows[-1]["mean_rdp_budget_fraction"],
            "completed_unused_uploads": sum(len(a["upload_ids"]) for a in payload["attempts"]
                                            if a["time"] <= rows[-1]["time"] and not a["opened"]),
            "retired_clients": rows[-1]["retired_count"], "time": rows[-1]["time"]}


def compare(payloads, arms=ARMS):
    selected_arms = tuple(arms)
    if (not payloads or len(set(selected_arms)) != len(selected_arms)
            or "committee_forecast" not in selected_arms or len(selected_arms) < 2):
        raise ValueError("comparison needs payloads and distinct baseline/committee arms")
    groups = {}
    for payload in payloads:
        audit_policy_study(payload)
        key = (payload["assignment"], payload["latency_log_std"], payload["seed"])
        groups.setdefault(key, {})[payload["arm"]] = payload
    paired, aggregate = [], []
    fields = ("source_sha256", "data_sha256", "writer_split_sha256", "assigned_writer_order_sha256",
              "trace_sha256", "initial_model_sha256", "model_dimension", "config", "protocol")
    for key, arms in sorted(groups.items()):
        if set(arms) != set(selected_arms):
            raise ValueError(f"missing arms in {key}")
        reference = arms[selected_arms[0]]
        if any(p[field] != reference[field] for p in arms.values() for field in fields):
            raise ValueError(f"unmatched comparison inputs in {key}")
        if any(not p["releases"] for p in arms.values()):
            raise ValueError("arm produced no successful releases")
        common_count = min(p["successful_releases"] for p in arms.values())
        common_time = min(p["releases"][-1]["time"] for p in arms.values())
        for arm in selected_arms:
            p = arms[arm]
            time_rows = [row for row in p["releases"] if row["time"] <= common_time]
            if not time_rows:
                raise ValueError("no common-clock observations")
            ema_metrics = ({"ema": {"own_endpoint": metrics(p, p["releases"], ema=True),
                                    "common_count": metrics(p, p["releases"][:common_count], ema=True),
                                    "common_time": metrics(p, time_rows, ema=True)}}
                           if p.get("ema") is not None else {})
            paired.append({"assignment": key[0], "latency_log_std": key[1], "seed": key[2], "arm": arm,
                           **ema_metrics,
                           "own_endpoint": metrics(p, p["releases"]),
                           "common_count": metrics(p, p["releases"][:common_count]),
                           "common_time": metrics(p, time_rows), "common_time_cutoff": common_time,
                           "audit": p["audit"], "stop_reason": p["stop_reason"]})
    conditions = sorted(set((row["assignment"], row["latency_log_std"]) for row in paired))
    for condition in conditions:
        for baseline in selected_arms:
            if baseline == "committee_forecast":
                continue
            for endpoint in ("common_count", "common_time"):
                for metric in ("accuracy_last10", "digit_accuracy_last10", "letter_accuracy_last10", "balanced_accuracy_last10"):
                    differences = []
                    for key in sorted(groups):
                        if key[:2] != condition:
                            continue
                        lookup = {r["arm"]: r for r in paired if (r["assignment"], r["latency_log_std"], r["seed"]) == key}
                        differences.append(100 * (lookup["committee_forecast"][endpoint][metric]
                                                  - lookup[baseline][endpoint][metric]))
                    aggregate.append({"assignment": condition[0], "latency_log_std": condition[1],
                                      "baseline": baseline, "endpoint": endpoint, "metric": metric, "seeds": len(differences),
                                      "committee_minus_client_pp_mean": float(np.mean(differences)),
                                      "paired_difference_sd_pp": float(np.std(differences, ddof=1)) if len(differences) > 1 else None,
                                      "paired_differences_pp": differences})
    return {"protocol": payloads[0]["protocol"], "paired_results": paired, "accuracy_differences": aggregate,
            "interpretation": "positive/negative validation differences, not universal policy optimality; three seeds describe variability, not a powered significance test"}


def settings(seeds, arms=ARMS):
    conditions = [("independent", 0.)] + [(assignment, 1.5) for assignment in ASSIGNMENTS]
    return [(arm, assignment, std, seed) for assignment, std in conditions
            for seed in seeds for arm in arms]


def child(args, setting):
    arm, assignment, std, seed = setting
    name = job_name(*setting)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--arm", arm,
               "--arms", ",".join(args.arms),
               "--assignment", assignment, "--latency-std", str(std), "--seed", str(seed),
               "--data-dir", str(args.data_dir), "--output-dir", str(args.output_dir)]
    if args.ema_decay is not None:
        command += ["--ema-decay", str(args.ema_decay)]
    print(f"LAUNCH {name}", flush=True)
    with (args.output_dir / f"{name}.log").open("a") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0"))
    return args.output_dir / f"{name}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--arm", choices=ARMS, default=ARMS[0])
    parser.add_argument("--arms", default=",".join(ARMS),
                        help="comma-separated comparison arms; include committee_forecast")
    parser.add_argument("--ema-decay", type=float, default=None,
                        help="optional evaluation-only model EMA; never feeds training")
    parser.add_argument("--assignment", choices=ASSIGNMENTS, default="independent")
    parser.add_argument("--latency-std", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "federated_emnist")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "policy_suitability")
    args = parser.parse_args()
    args.arms = tuple(args.arms.split(","))
    seeds = [int(value) for value in args.seeds.split(",")]
    if (not 1 <= args.jobs <= 4 or args.seed < 0 or not seeds or len(set(seeds)) != len(seeds)
            or min(seeds) < 0 or not np.isfinite(args.latency_std) or args.latency_std < 0):
        parser.error("jobs must be 1..4; seeds distinct/nonnegative; latency std finite/nonnegative")
    if (len(args.arms) < 2 or len(set(args.arms)) != len(args.arms)
            or not set(args.arms) <= set(ARMS) or "committee_forecast" not in args.arms):
        parser.error("comparison arms must be distinct known arms including committee_forecast")
    if args.ema_decay is not None and (not np.isfinite(args.ema_decay) or not 0 <= args.ema_decay < 1):
        parser.error("EMA decay must be finite and in [0, 1)")
    if args.dry_run:
        print(json.dumps(experiment_protocol(args.arms, args.ema_decay)
                         | {"requested_settings": settings(seeds, args.arms)}, indent=2))
        return
    args.data_dir, args.output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    if args.all or args.summarize:
        _atomic_json(args.output_dir / "protocol.json", experiment_protocol(args.arms, args.ema_decay))
        if args.all:
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                paths = list(pool.map(lambda setting: child(args, setting), settings(seeds, args.arms)))
        else:
            paths = [args.output_dir / f"{job_name(*setting)}.json" for setting in settings(seeds, args.arms)]
        summary = compare([json.loads(path.read_text()) for path in paths], args.arms)
        _atomic_json(args.output_dir / "comparison_summary.json", summary)
        for row in summary["accuracy_differences"]:
            if row["metric"] != "accuracy_last10":
                continue
            print(f"{row['assignment']:12s} lat={row['latency_log_std']:g} vs {row['baseline']:20s} "
                  f"{row['endpoint']:12s}: {row['committee_minus_client_pp_mean']:+.2f} pp", flush=True)
    else:
        run_one(args)


if __name__ == "__main__":
    main()

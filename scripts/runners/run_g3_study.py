"""Run the frozen G3 study, one arm/seed or the resumable full grid.

Raw outputs include the *hidden* selected-client IDs. Keep the output
directory private; publish only aggregate analyses that do not reveal the
inclusion sample alongside a released model.

Examples (from asyncddp/):
  uv run python scripts/runners/run_g3_study.py --dry-run
  uv run python scripts/runners/run_g3_study.py --regime cifar10_iid_independent_latency \
      --arm fixed_rdp_cap --seed 1
  uv run python scripts/runners/run_g3_study.py --all --jobs 4
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from asyncddp.simulator import make_simulation_trace, run_simulation
from run_g3_pilot import MANIFEST, _select, make_config


def _source_fingerprint() -> str:
    digest = hashlib.sha256()
    sources = sorted((ROOT / "asyncddp").rglob("*.py")) + [
        ROOT / "scripts" / "runners" / "run_g3_pilot.py", Path(__file__)
    ]
    matched = ROOT / "scripts" / "runners" / "run_matched_curator.py"
    if matched.exists():
        sources.append(matched)
    for source in sources:
        digest.update(str(source.relative_to(ROOT)).encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        return [_json_safe(item) for item in sorted(value)]
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    return value


def _atomic_json(path: Path, payload: dict) -> None:
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(_json_safe(payload), stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _job_id(regime: str, arm: str, seed: int,
            noise_share_source: str = "clients") -> str:
    base = f"{regime}__{arm}__seed{seed}"
    return base if noise_share_source == "clients" else f"{base}__{noise_share_source}"


def _run_one(manifest: dict, regime: dict, arm: dict, seed: int,
             output_dir: Path,
             retirement_threshold: float | None = None,
             noise_share_source: str | None = None,
             attempt_limit: int | None = None) -> str:
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg = make_config(manifest, regime, arm, seed,
                      manifest["common"]["n_rounds_max"],
                      noise_share_source=noise_share_source)
    job_id = _job_id(regime["id"], arm["id"], seed, cfg.noise_share_source)
    if attempt_limit is not None:
        job_id += f"__pilot{attempt_limit}"
    destination = output_dir / f"{job_id}.json"
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    source_hash = _source_fingerprint()
    if destination.exists():
        old = json.loads(destination.read_text(encoding="utf-8"))
        if (old.get("manifest_sha256") != manifest_hash
                or old.get("source_sha256") != source_hash
                or (retirement_threshold is not None
                    and old.get("retirement_threshold") != retirement_threshold)):
            raise RuntimeError(f"Existing result has different inputs: {destination}")
        return f"SKIP complete: {destination}"

    if retirement_threshold is not None:
        cfg.retirement_threshold = retirement_threshold
    cache_name = {
        "cifar10_pretrained": "cifar10_resnet18_features.pt",
        "dbpedia": "dbpedia_distilbert_features.pt",
    }[cfg.dataset]
    cache = ROOT / "data" / cache_name
    if not cache.is_file():
        raise FileNotFoundError(f"missing cached features: {cache}")

    trace = make_simulation_trace(cfg)
    trace_hash = hashlib.sha256()
    for values in (trace.latency_rates, trace.latency_draws,
                   trace.inclusion_uniforms):
        trace_hash.update(values.tobytes())
    print(f"START {job_id}", flush=True)
    started = time.perf_counter()
    result = (run_simulation(cfg, trace=trace) if attempt_limit is None
              else run_simulation(cfg, trace=trace, attempt_limit=attempt_limit))
    runtime = time.perf_counter() - started

    releases = len(result.participants_per_round)
    aligned = (
        result.contributors_per_round,
        result.denied_clients_per_round,
        result.noise_multiplier_per_round,
        result.inclusion_rate_per_round,
        result.release_time_per_round,
        result.release_attempt_indices,
        result.release_accuracies,
        result.release_balanced_accuracy,
        result.release_min_class_accuracy,
        result.release_per_class_accuracy,
    )
    if not all(len(series) == releases for series in aligned):
        raise AssertionError("successful-release telemetry is misaligned")
    if arm["enforce_privacy_cap"]:
        largest = max(result.active_accountant_epsilon.values(), default=0.0)
        if largest > cfg.target_epsilon + 1e-6:
            raise AssertionError(f"active RDP cap exceeded: {largest}")
    if any(len(clients) != len(set(clients))
           for clients in result.participants_per_round):
        raise AssertionError("duplicate charged client in a release")
    if any(not set(contributors).issubset(charged)
           for contributors, charged in zip(result.contributors_per_round,
                                            result.participants_per_round)):
        raise AssertionError("contributor outside the charged set")

    accuracy_at_release = dict(zip(result.release_attempt_indices,
                                   result.release_accuracies))
    attempt_accuracy = []
    latest_accuracy = None
    for attempt in range(1, len(result.per_round_time) + 1):
        latest_accuracy = accuracy_at_release.get(attempt, latest_accuracy)
        attempt_accuracy.append(latest_accuracy)
    tail = result.release_accuracies[-10:]
    attempted_tail = attempt_accuracy[-10:]
    payload = {
        "status": "completed" if releases else "completed_no_release",
        "visibility": "analysis_only_not_a_protocol_transcript",
        "warning": "Contains hidden inclusion outcomes and client-level metadata.",
        "privacy_status": ("trusted_curator_lattice_rdp_reference"
                           if cfg.noise_share_source == "trusted_curator"
                           else arm["privacy_status"]),
        "config": asdict(cfg),
        "pilot_attempt_limit": attempt_limit,
        "initial_model_sha256": result.initial_model_sha256,
        "partition_sha256": result.partition_sha256,
        "model_dimension": result.model_dimension,
        "study_status": (
            "matched_trusted_curator_reference"
            if cfg.noise_share_source == "trusted_curator" else
            "method_revision_committee_lattice_accounting"
            if cfg.noise_share_source == "committee"
            else "original_frozen_g3_configuration"
        ),
        "accountant": (
            "poisson_single_lattice_rdp"
            if cfg.noise_share_source == "trusted_curator" else
            "poisson_lattice_rdp_with_share_bridge"
            if cfg.noise_share_source == "committee"
            else "legacy_poisson_gaussian_rdp_proxy"
        ),
        "time_units": "synthetic_exponential_response_time_not_wall_clock",
        "manifest_sha256": manifest_hash,
        "source_sha256": source_hash,
        "trace_sha256": trace_hash.hexdigest(),
        "regime": regime["id"], "arm": arm["id"], "seed": seed,
        "noise_share_source": cfg.noise_share_source,
        "committee_size": cfg.committee_size,
        "honest_live_floor": cfg.honest_live_floor,
        "live_privatisers": cfg.live_privatisers,
        "retirement_threshold": cfg.retirement_threshold,
        "data_cache": str(cache), "data_cache_bytes": cache.stat().st_size,
        "runtime_seconds": runtime,
        "attempts_requested": cfg.n_rounds,
        "attempts_executed": len(result.per_round_time),
        "successful_releases": releases,
        "primary_mean_accuracy_last_10_successful_releases": (
            sum(tail) / len(tail) if tail else None
        ),
        "mean_accuracy_last_10_attempts": (
            sum(attempted_tail) / len(attempted_tail)
            if attempted_tail and all(value is not None for value in attempted_tail)
            else None
        ),
        "attempt_completion_times": result.per_round_time,
        "attempt_accuracy": attempt_accuracy,
        "attempt_loss": result.round_losses,
        "release_attempt_indices": result.release_attempt_indices,
        "release_completion_times": result.release_time_per_round,
        "release_accuracy": result.release_accuracies,
        "release_balanced_accuracy": result.release_balanced_accuracy,
        "release_min_class_accuracy": result.release_min_class_accuracy,
        "release_per_class_accuracy": result.release_per_class_accuracy,
        "charged_clients_per_release": result.participants_per_round,
        "contributors_per_release": result.contributors_per_round,
        "denied_clients_per_release": result.denied_clients_per_round,
        "noise_multiplier_per_release": result.noise_multiplier_per_round,
        "inclusion_rate_per_release": result.inclusion_rate_per_round,
        "retired_clients_per_release": result.retired_clients_per_round,
        "latency_rates": result.latency_rates.tolist(),
        "client_class_counts": result.client_class_counts,
        "per_client_charges": result.per_client_participation,
        "per_client_contributions": result.per_client_contributions,
        "active_accountant_epsilon": result.active_accountant_epsilon,
        "max_active_accountant_epsilon": max(
            result.active_accountant_epsilon.values(), default=0.0
        ),
    }
    _atomic_json(destination, payload)
    return f"COMPLETE: {destination} ({releases} releases; {runtime:.1f}s)"


def _all_jobs(manifest: dict) -> list[tuple[dict, dict, int]]:
    return [
        (regime, arm, seed)
        for regime in manifest["main_regimes"] + manifest["replication_regimes"]
        for seed in regime["seeds"]
        for arm in manifest["arms"]
    ]


def _launch_child(job: tuple[dict, dict, int], output_dir: Path,
                  retirement_threshold: float | None = None,
                  noise_share_source: str | None = None) -> tuple[str, int]:
    regime, arm, seed = job
    job_id = _job_id(regime["id"], arm["id"], seed,
                     noise_share_source or "clients")
    destination = output_dir / f"{job_id}.log"
    command = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--regime", regime["id"], "--arm", arm["id"], "--seed", str(seed),
        "--output-dir", str(output_dir),
    ]
    if retirement_threshold is not None:
        command.extend(["--retirement-threshold", str(retirement_threshold)])
    if noise_share_source is not None:
        command.extend(["--noise-share-source", noise_share_source])
    with destination.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(command, stdout=stream,
                                   stderr=subprocess.STDOUT, check=False)
    return job_id, completed.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--regime")
    parser.add_argument("--arm")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--retirement-threshold", type=float,
                        help="Set the same per-client retirement margin for every arm")
    parser.add_argument("--noise-share-source", choices=("clients", "committee"),
                        help="Override the frozen manifest's noise placement")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" / "g3_study_private")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if (args.retirement_threshold is not None
            and not 0.0 <= args.retirement_threshold < 1.0):
        parser.error("--retirement-threshold must be in [0, 1)")
    if args.all and (args.regime is not None or args.seed is not None):
        parser.error("--all cannot be combined with --regime or --seed")
    if not args.all and not args.dry_run and None in (args.regime, args.arm,
                                                      args.seed):
        parser.error("one job requires --regime, --arm, and --seed")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["status"] != "confirmatory_not_launched":
        raise ValueError("unexpected G3 manifest status")
    jobs = _all_jobs(manifest)
    if len(jobs) != (manifest["main_run_count"]
                     + manifest["replication_run_count"]):
        raise AssertionError("manifest run counts do not match its grid")
    if args.all and args.arm is not None:
        jobs = [job for job in jobs if job[1]["id"] == args.arm]
        if not jobs:
            parser.error(f"unknown arm {args.arm!r}")
    source = args.noise_share_source or manifest["common"].get(
        "noise_share_source", "clients")
    if args.dry_run:
        for regime, arm, seed in jobs:
            print(_job_id(regime["id"], arm["id"], seed, source))
        print(f"{len(jobs)} jobs; no training launched")
        return
    if not args.all:
        regime = _select(manifest["main_regimes"]
                         + manifest["replication_regimes"], args.regime, "regime")
        arm = _select(manifest["arms"], args.arm, "arm")
        if args.seed not in regime["seeds"]:
            parser.error(f"seed {args.seed} not in {regime['id']}")
        print(_run_one(manifest, regime, arm, args.seed,
                       args.output_dir, args.retirement_threshold,
                       noise_share_source=args.noise_share_source), flush=True)
        return

    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for future in as_completed({
            pool.submit(_launch_child, job, args.output_dir,
                        args.retirement_threshold,
                        source): job
            for job in jobs
        }):
            job_id, code = future.result()
            print(f"{job_id}: {'OK' if code == 0 else f'FAILED ({code})'}",
                  flush=True)
            if code:
                failures.append(job_id)
    if failures:
        raise SystemExit(f"{len(failures)} G3 jobs failed; inspect their logs")


if __name__ == "__main__":
    main()

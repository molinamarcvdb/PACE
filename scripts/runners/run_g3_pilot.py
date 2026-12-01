"""Unreported G3 feasibility pilot on the preregistered study configuration.

The pilot executes only a few attempts but retains the full calibration
horizon. It therefore does not produce confirmatory utility numbers. It verifies that the
cached task, common trace, exact-noise path, RDP cap, and new telemetry run
together before the full training grid is scheduled.

Examples (from asyncddp/):
  uv run python scripts/runners/run_g3_pilot.py --dry-run
  uv run python scripts/runners/run_g3_pilot.py \
    --regime cifar10_iid_independent_latency --arm fixed_rdp_cap --rounds 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from asyncddp.simulator import (
    FLConfig, _client_class_counts, _create_dataloaders,
    make_simulation_trace, run_simulation,
)

MANIFEST = ROOT / "results" / "g3_study_manifest.json"  # not shipped; only the pilot CLI reads it


def _select(items: list[dict], item_id: str, kind: str) -> dict:
    for item in items:
        if item["id"] == item_id:
            return item
    raise ValueError(f"unknown {kind} {item_id!r}; choices: {[x['id'] for x in items]}")


def make_config(manifest: dict, regime: dict, arm: dict, seed: int,
                rounds: int, *, noise_share_source: str | None = None) -> FLConfig:
    """Build one study arm without silently changing its common settings."""
    common = manifest["common"]
    return FLConfig(
        mode="distributed_adaptive",
        dataset=regime["dataset"],
        partition=regime["partition"],
        correlated_partition=regime["correlated_partition"],
        dirichlet_alpha=regime.get("dirichlet_alpha", 0.5),
        spending_policy=arm["policy"],
        use_rdp_safety=arm["use_rdp_safety"],
        enforce_privacy_cap=arm["enforce_privacy_cap"],
        n_clients=common["n_clients"],
        buffer_size=common["buffer_size"],
        n_selected=common["n_selected_expected"],
        n_rounds=rounds,
        target_epsilon=common["target_epsilon"],
        target_delta=common["target_delta"],
        clip_norm=common["clip_norm"],
        min_eligible=common["min_eligible"],
        local_epochs=common["local_epochs"],
        local_lr=common["local_lr"],
        server_lr=common["server_lr"],
        server_momentum=common["server_momentum"],
        latency_dist=common["latency_dist"],
        latency_log_std=common["latency_log_std"],
        noise_overhead=common["noise_overhead"],
        noise_share_source=(noise_share_source or
                            common.get("noise_share_source", "clients")),
        committee_size=common.get("committee_size", 8),
        honest_live_floor=common.get("honest_live_floor", 6),
        live_privatisers=common.get("live_privatisers"),
        exact_noise=common["exact_noise"],
        subsample_mode=common["subsample_mode"],
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--partition-only", action="store_true",
                        help="check the data/latency correlation without training")
    parser.add_argument("--regime", default="cifar10_iid_independent_latency")
    parser.add_argument("--arm", default="fixed_rdp_cap")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--noise-share-source", choices=("clients", "committee"),
                        help="Override the frozen manifest's noise placement")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "g3_pilot_private")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    regimes = manifest["main_regimes"] + manifest["replication_regimes"]
    regime = _select(regimes, args.regime, "regime")
    arm = _select(manifest["arms"], args.arm, "arm")
    if args.seed not in regime["seeds"]:
        parser.error(f"seed {args.seed} is not preregistered for {args.regime}")

    cfg = make_config(manifest, regime, arm, args.seed,
                      manifest["common"]["n_rounds_max"],
                      noise_share_source=args.noise_share_source)
    cache_name = {
        "cifar10_pretrained": "cifar10_resnet18_features.pt",
        "dbpedia": "dbpedia_distilbert_features.pt",
    }[cfg.dataset]
    cache = ROOT / "data" / cache_name
    print(json.dumps({
        "purpose": "unreported feasibility pilot",
        "regime": args.regime, "arm": args.arm, "seed": args.seed,
        "noise_share_source": cfg.noise_share_source,
        "accountant": (
            "poisson_lattice_rdp_with_share_bridge"
            if cfg.noise_share_source == "committee"
            else "legacy_poisson_gaussian_rdp_proxy"
        ),
        "committee_size": cfg.committee_size,
        "honest_live_floor": cfg.honest_live_floor,
        "live_privatisers": cfg.live_privatisers,
        "attempt_limit": args.rounds,
        "calibration_horizon": cfg.n_rounds,
        "data_cache": str(cache),
        "data_cache_exists": cache.is_file(),
        "output_dir": str(args.output_dir),
    }, indent=2), flush=True)
    if args.dry_run:
        return
    if not cache.is_file():
        raise SystemExit(f"missing cached feature file: {cache}")

    trace = make_simulation_trace(cfg)
    if args.partition_only:
        loaders, _, _, _ = _create_dataloaders(
            cfg.n_clients, batch_size=64, rng=np.random.default_rng(cfg.seed),
            dataset=cfg.dataset, partition=cfg.partition,
            dirichlet_alpha=cfg.dirichlet_alpha,
            latency_rates=trace.latency_rates,
            correlated_partition=cfg.correlated_partition,
        )
        counts = [_client_class_counts(loader) for loader in loaders]
        order = np.argsort(trace.latency_rates)
        groups = np.array_split(order, 3)
        by_group = {}
        for name, group in zip(("slow", "medium", "fast"), groups):
            class_totals: dict[int, int] = {}
            for cid in group:
                for label, count in counts[int(cid)].items():
                    class_totals[label] = class_totals.get(label, 0) + count
            by_group[name] = {
                "clients": len(group),
                "samples": sum(class_totals.values()),
                "class_counts": class_totals,
            }
        print(json.dumps({
            "purpose": "aggregate partition diagnostic, no training",
            "regime": args.regime, "seed": args.seed,
            "clients_without_data": sum(not counts_one for counts_one in counts),
            "min_samples_per_client": min(sum(x.values()) for x in counts),
            "max_samples_per_client": max(sum(x.values()) for x in counts),
            "by_latency_tertile": by_group,
        }, indent=2), flush=True)
        return
    fingerprint = hashlib.sha256()
    for values in (trace.latency_rates, trace.latency_draws, trace.inclusion_uniforms):
        fingerprint.update(values.tobytes())
    started = time.perf_counter()
    result = run_simulation(cfg, trace=trace, attempt_limit=args.rounds)
    elapsed = time.perf_counter() - started
    active_max = max(result.active_accountant_epsilon.values(), default=0.0)
    if arm["enforce_privacy_cap"] and active_max > cfg.target_epsilon + 1e-6:
        raise AssertionError("pilot exceeded active RDP cap")
    if not result.participants_per_round:
        raise AssertionError("pilot produced no release")
    if not (len(result.participants_per_round)
            == len(result.contributors_per_round)
            == len(result.noise_multiplier_per_round)
            == len(result.release_time_per_round)):
        raise AssertionError("per-release telemetry is misaligned")

    payload = {
        "status": "pilot_not_confirmatory",
        "visibility": "analysis_only_not_a_protocol_transcript",
        "warning": (
            "Contains hidden inclusion outcomes and client-level metadata. "
            "Do not publish beside a protected model or treat as an adversary view."
        ),
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "trace_sha256": fingerprint.hexdigest(),
        "regime": args.regime, "arm": args.arm, "seed": args.seed,
        "noise_share_source": cfg.noise_share_source,
        "accountant": (
            "poisson_lattice_rdp_with_share_bridge"
            if cfg.noise_share_source == "committee"
            else "legacy_poisson_gaussian_rdp_proxy"
        ),
        "committee_size": cfg.committee_size,
        "honest_live_floor": cfg.honest_live_floor,
        "live_privatisers": cfg.live_privatisers,
        "rounds_requested": args.rounds,
        "calibration_horizon": cfg.n_rounds,
        "runtime_seconds": elapsed,
        "rounds_attempted": len(result.per_round_time),
        "releases": len(result.participants_per_round),
        "max_active_accountant_epsilon": active_max,
        "round_accuracies": result.round_accuracies,
        "release_accuracies": result.release_accuracies,
        "release_attempt_indices": result.release_attempt_indices,
        "round_balanced_accuracy": result.round_balanced_accuracy,
        "round_min_class_accuracy": result.round_min_class_accuracy,
        "attempt_completion_times": result.per_round_time,
        "release_completion_times": result.release_time_per_round,
        "charged_clients_per_release": result.participants_per_round,
        "contributors_per_release": result.contributors_per_round,
        "denied_clients_per_release": result.denied_clients_per_round,
        "noise_multiplier_per_release": result.noise_multiplier_per_round,
        "inclusion_rate_per_release": result.inclusion_rate_per_round,
        "client_class_counts": result.client_class_counts,
        "per_client_charges": result.per_client_participation,
        "per_client_contributions": result.per_client_contributions,
        "active_accountant_epsilon": result.active_accountant_epsilon,
    }
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination = args.output_dir / (
        f"{args.regime}__{args.arm}__seed{args.seed}"
        f"__a{args.rounds}_h{cfg.n_rounds}"
        f"{'__committee' if cfg.noise_share_source == 'committee' else ''}.json"
    )
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.stem}-", suffix=".tmp", dir=args.output_dir
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f"PILOT COMPLETE: {destination} ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

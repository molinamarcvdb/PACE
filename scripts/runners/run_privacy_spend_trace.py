#!/usr/bin/env python3
"""Regenerate exact eligibility traces for the headline privacy-spend plot.

This runner deliberately evaluates only the two mechanisms displayed in the
plot: population-level PLD calibration and per-client PLD retirement.
It uses the full training path so the stored eligibility traces correspond to
the actual reported experiment, not to an endpoint interpolation or a new
scheduler draw.  Results are written to a distinct file and do not overwrite
the pooled canary/audit outputs.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_param_canary_audit import run_policy  # noqa: E402
DATASETS = ("cifar10_pretrained", "dbpedia")
CONDITIONS = (
    ("pld_population", "fixed", False, True, False, False),
    ("pld_fixed", "fixed", False, True, False, True),
)
SEEDS = range(1, 9)
COMMON = dict(
    n_clients=1000,
    n_selected=100,
    n_rounds=100,
    buffer_size=200,
    n_canary_clients=200,
    min_eligible=50,
    target_epsilon=10.0,
    target_delta=1e-5,
    latency_log_std=1.5,
    latency_dist="lognormal",
    n_shadow=5000,
    local_lr=0.01,
    local_epochs=1,
    server_lr=1.0,
    server_momentum=0.0,
    amplify_by_sampling=False,
    subsample_mode="poisson",
)


def compact_trace(result: dict) -> dict:
    """Keep the eligibility data and metadata needed for the spending plot."""
    return {
        "canary_cids": result["canary_cids"],
        "latency_rates": result["latency_rates"],
        "eligible_canaries_per_release": result["eligible_canaries_per_release"],
        "participation": result["participation"],
        "theoretical_eps": result["theoretical_eps"],
    }


def main() -> None:
    path = ROOT / "results" / "privacy_spend_traces_eps10_n1k.json"
    output: dict = (json.loads(path.read_text()) if path.exists()
                    else {"config": COMMON, "datasets": {}})
    requested_dataset = os.environ.get("DATASET")
    datasets = (requested_dataset,) if requested_dataset else DATASETS
    if any(dataset not in DATASETS for dataset in datasets):
        raise SystemExit(f"unknown DATASET={requested_dataset!r}")

    for dataset in datasets:
        cells: dict = {}
        for label, policy, use_rdp, use_pld, use_clt, enforce_cap in CONDITIONS:
            traces = []
            for seed in SEEDS:
                result = run_policy(
                    dataset=dataset,
                    policy=policy,
                    use_rdp_safety=use_rdp,
                    use_pld_safety=use_pld,
                    use_clt_gdp=use_clt,
                    enforce_privacy_cap=enforce_cap,
                    seed=seed,
                    **COMMON,
                )
                traces.append({"seed": seed, **compact_trace(result)})
                print(f"[trace {dataset}/{label}] seed {seed} saved", flush=True)
            cells[label] = traces
        output["datasets"][dataset] = cells

        path.write_text(json.dumps(output) + "\n")
        print(f"Wrote checkpoint {path}", flush=True)


if __name__ == "__main__":
    main()

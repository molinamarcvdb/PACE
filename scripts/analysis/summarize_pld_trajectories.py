#!/usr/bin/env python3
"""Summarize final per-client PLD spend for the controlled trajectory plot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TRACE_PATH = ROOT / "results" / "privacy_spend_traces_eps10_n1k.json"
OUTPUT_PATH = ROOT / "results" / "controlled_pld_trajectory_summary.json"
CONDITIONS = ("pld_population", "pld_fixed")


def main() -> None:
    payload = json.loads(TRACE_PATH.read_text())
    summary = {"target_epsilon": 10.0, "datasets": {}}
    for dataset, cells in payload["datasets"].items():
        summary["datasets"][dataset] = {}
        for condition in CONDITIONS:
            grouped = {"slow": [], "medium": [], "fast": []}
            charges = {"slow": [], "medium": [], "fast": []}
            for trace in cells[condition]:
                cids = np.asarray(trace["canary_cids"], dtype=int)
                rates = np.asarray([trace["latency_rates"][cid] for cid in cids])
                low, high = np.percentile(rates, [33, 66])
                for rate, count, epsilon in zip(
                    rates, trace["participation"], trace["theoretical_eps"]
                ):
                    group = "slow" if rate <= low else "medium" if rate <= high else "fast"
                    grouped[group].append(float(epsilon))
                    charges[group].append(int(count))
            summary["datasets"][dataset][condition] = {
                group: {
                    "n": len(values),
                    "epsilon_median": float(np.median(values)),
                    "epsilon_q25": float(np.quantile(values, 0.25)),
                    "epsilon_q75": float(np.quantile(values, 0.75)),
                    "epsilon_max": float(np.max(values)),
                    "fraction_over_target": float(np.mean(np.asarray(values) > 10.0)),
                    "charges_median": float(np.median(charges[group])),
                    "charges_max": int(np.max(charges[group])),
                }
                for group, values in grouped.items()
            }
    OUTPUT_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

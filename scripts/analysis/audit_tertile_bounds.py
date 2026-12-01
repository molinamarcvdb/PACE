"""Per-tertile numbers for the canary audit of Section 7.2 (Figure 2).

For each dataset and condition (population-calibrated noise without enforcement,
and the same noise with the per-client RDP filter), reports per latency tertile
the AUC, the canary detection rate at false-positive rates 1e-2 and 1e-3, and a
95% Clopper-Pearson lower bound on epsilon at that threshold. Positives are the
final-model canary cosines; negatives are the 40,000 pooled never-injected
directions. Usage:

  audit_tertile_bounds.py [--results-dir results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

DATASETS = [("cifar10_pretrained", "CIFAR-10"), ("dbpedia", "DBpedia")]
CONDITIONS = [("pld_population", "without enforcement"), ("rdp_filter_v2", "with enforcement")]
TERTILES = ("slow", "medium", "fast")


def cp_lower(k: int, n: int, alpha: float = .05) -> float:
    return 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))


def cp_upper(k: int, n: int, alpha: float = .05) -> float:
    return 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()
    for tag, name in DATASETS:
        runs = json.load(open(args.results_dir / f"intermediate_canary_eps10_n1k_{tag}.json"))
        pooled = json.load(open(args.results_dir / f"accountant_canary_pooled_eps10_n1k_{tag}.json"))
        negatives = np.array(pooled["unsafe"]["shadow_cosines"])
        for key, label in CONDITIONS:
            for tertile in TERTILES:
                records = [r for r in runs[key]["canary_records"] if r["latency_group"] == tertile]
                pos = np.array([r["final_score"] for r in records])
                auc = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(negatives))], np.r_[pos, negatives])
                cells = []
                for fpr in (1e-2, 1e-3):
                    threshold = np.quantile(negatives, 1 - fpr)
                    k, k_neg = int((pos > threshold).sum()), int((negatives > threshold).sum())
                    low, high = cp_lower(k, len(pos)), cp_upper(k_neg, len(negatives))
                    eps = np.log(low / high) if low > 0 else float("nan")
                    cells.append(f"FPR {fpr:g}: TPR {k / len(pos):.3f}, eps >= {eps:.2f}")
                print(f"{name:8s} {label:20s} {tertile:6s} n={len(pos)} AUC {auc:.3f} | " + " | ".join(cells))


if __name__ == "__main__":
    main()

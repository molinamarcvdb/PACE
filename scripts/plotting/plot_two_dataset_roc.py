"""Two-dataset membership-inference ROC grid for the paper's audit figure.

Rows are datasets, columns compare enforcement or accountants, and each panel holds one
ROC curve per latency tertile: pooled canary cosines as positives against the
pooled shadow set as negatives. Log-log axes, since what matters for a privacy
audit is the low-FPR corner (Carlini et al. 2022), not the bulk of the curve.

Unlike plot_canary_roc.py, which takes one run's JSON, this consumes the
pooled outputs of run_gdp_rdp_param_canary_scaled.py for both datasets, where
tertile membership and the shadow pool have already been aggregated over
seeds. Writes the PNG and PDF given by --out.

Usage:
    python scripts/plotting/plot_two_dataset_roc.py [--scale n1k]
    python scripts/plotting/plot_two_dataset_roc.py --population-source controlled
    python scripts/plotting/plot_two_dataset_roc.py --population-source controlled --layout enforcement

The controlled option reuses the saved PLD-population scores, rather than
relabelling the original legacy-GDP uncapped scores as PLD-population.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
# Matplotlib otherwise emits Type 3 glyphs in PDF output. Embed TrueType
# outlines so the paper passes publication font checks and text remains
# searchable in the vector figure.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

GROUP_COLOR = {"slow": "#0072B2", "medium": "#666666", "fast": "#D55E00"}
GROUP_STYLE = {"slow": "--", "medium": "-.", "fast": "-"}
GROUP_ORDER = ("slow", "medium", "fast")
CONDITIONS = [
    ("unsafe", "Population"),
    ("clt_gdp", "CLT-GDP"),
    ("rdp_certified", "RDP"),
    ("pld_fixed", "PLD"),
]
TARGET_FPR = 1e-3


def load_conditions(results_dir: Path, scale: str, tag: str, population_source: str):
    """Reuse saved scores, distinguishing the original and controlled audits.

    The controlled PLD run supplies its own canary scores. Its final-model
    null uses the retained empirical random-direction pool. A uniform unseen
    direction has the same cosine distribution against any fixed unit drift,
    so this null pool can be shared without transferring injected scores.
    The capped conditions are returned unchanged.
    """
    path = results_dir / f"accountant_canary_pooled_eps10_{scale}_{tag}.json"
    with path.open() as stream:
        pooled = json.load(stream)
    conditions = list(CONDITIONS)
    if population_source == "legacy":
        return pooled, conditions
    if population_source != "controlled":
        raise ValueError("unknown population source")
    path = results_dir / f"intermediate_canary_eps10_{scale}_{tag}.json"
    with path.open() as stream:
        intermediate = json.load(stream)
    controlled = intermediate["pld_population"]
    if (controlled["accountant_mode"] != "pld"
            or controlled["enforce_privacy_cap"] is not False
            or controlled["config"] != pooled["unsafe"]["config"]
            or controlled["seeds"] != pooled["unsafe"]["seeds"]):
        raise ValueError("controlled population audit does not match the plotted setup")
    pooled["pld_population"] = {
        group: [float(record["final_score"])
                for record in controlled["canary_records"]
                if record["latency_group"] == group]
        for group in GROUP_ORDER
    }
    pooled["pld_population"]["shadow_cosines"] = pooled["unsafe"]["shadow_cosines"]
    conditions[0] = ("pld_population", "PLD-population")
    # Same sigma and seeds, enforced by the paper's fixed-order RDP filter.
    enforced = intermediate.get("rdp_filter_v2")
    if enforced is not None:
        if (enforced["accountant_mode"] != "pld" or enforced["enforce_privacy_cap"] is not True
                or enforced.get("filter_cap") != "rdp_v2"
                or enforced["config"] != controlled["config"]
                or enforced["seeds"] != controlled["seeds"]):
            raise ValueError("RDP-filter audit does not match the population control")
        pooled["rdp_filter_v2"] = {
            group: [float(record["final_score"])
                    for record in enforced["canary_records"]
                    if record["latency_group"] == group]
            for group in GROUP_ORDER
        }
        pooled["rdp_filter_v2"]["shadow_cosines"] = pooled["unsafe"]["shadow_cosines"]
        conditions.append(("rdp_filter_v2", "RDP filter"))
    return pooled, conditions


def conditions_for_layout(conditions, layout: str, enforced: str = "pld_fixed"):
    """Select panels without changing scores or accepting an unmatched control."""
    if layout == "accountants":
        return [c for c in conditions if c[0] != "rdp_filter_v2"]
    if layout != "enforcement":
        raise ValueError("unknown ROC layout")
    keys = {key for key, _ in conditions}
    if not {"pld_population", enforced}.issubset(keys):
        raise ValueError("enforcement layout requires the controlled PLD population audit")
    return [("pld_population", "Without enforcement"),
            (enforced, "Per-client enforcement")]


def _tpr_at_fpr(fpr: np.ndarray, tpr: np.ndarray, target: float) -> float:
    if target <= fpr[0]:
        return float(tpr[0])
    if target >= fpr[-1]:
        return float(tpr[-1])
    return float(np.interp(target, fpr, tpr))


def _panel(ax, cond: dict, title: str | None, ylabel: str | None, compact: bool = False):
    shadow = np.asarray(cond["shadow_cosines"], dtype=float)
    x_ref = np.geomspace(2e-5, 1.0, 200)
    ax.plot(x_ref, x_ref, "k:", lw=0.7 if compact else 1.0, alpha=0.6, zorder=1)
    ax.axvline(TARGET_FPR, color="#999999", lw=0.55 if compact else 0.7, ls=":", alpha=0.65)

    for gname in GROUP_ORDER:
        pos = np.asarray(cond[gname], dtype=float)
        if pos.size < 3:
            continue
        # One-sided score fixed by the attack construction: an injected
        # canary update moves the model along its own direction, so a larger
        # signed cosine is stronger evidence of membership.
        y = np.concatenate([np.ones(pos.size), np.zeros(shadow.size)])
        s = np.concatenate([pos, shadow])
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        t = _tpr_at_fpr(fpr, tpr, TARGET_FPR)
        ax.plot(np.clip(fpr, 2e-5, None), np.clip(tpr, 1e-4, None),
                color=GROUP_COLOR[gname], ls=GROUP_STYLE[gname],
                lw=(1.3 if gname == "fast" else 1.05) if compact else (1.8 if gname == "fast" else 1.5), zorder=3)

    ax.set_xscale("log"); ax.set_yscale("log")
    if compact:
        ax.set_xlim(2e-5, 1.0); ax.set_ylim(1e-3, 1.0)
        ax.set_xticks([1e-4, 1e-2, 1.0]); ax.set_xticklabels([r"$10^{-4}$", r"$10^{-2}$", r"$1$"])
        ax.set_yticks([1e-3, 1e-2, 1e-1, 1.0]); ax.set_yticklabels([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"])
        ax.minorticks_off()
        ax.grid(True, which="major", color="#e4e3df", lw=0.45)
        ax.tick_params(labelsize=6.2, pad=1.5, length=2, width=.5)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(.6)
    else:
        ax.set_xlim(2e-5, 1.0); ax.set_ylim(1e-4, 1.0)
        ax.set_xticks([2e-5, np.sqrt(2e-5), 1.0])
        ax.set_xticklabels([r"$2\times10^{-5}$", r"$4.5\times10^{-3}$", r"$10^{0}$"])
        ax.set_yticks([1e-4, 1e-2, 1.0])
        ax.grid(True, which="major", color="#dddddd", lw=0.5)
        ax.tick_params(labelsize=7.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title, fontsize=7 if compact else 10.5, weight="normal" if compact else "bold", pad=3 if compact else 6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=6.6 if compact else 11, labelpad=2 if compact else 4)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scale", default="n1k")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--population-source", choices=("legacy", "controlled"),
                   default="legacy", help="Use the saved matched-PLD uncapped run when controlled")
    p.add_argument("--layout", choices=("accountants", "enforcement"),
                   default="accountants", help="Full accountant grid or matched PLD enforcement pair")
    p.add_argument("--enforced", choices=("pld_fixed", "rdp_filter_v2"), default="pld_fixed",
                   help="enforced panel: PLD lookup or the paper's RDP filter (accountant v2)")
    p.add_argument("--out", default="figures/enforcement_canary_roc.png")
    args = p.parse_args()
    if args.layout == "enforcement" and args.population_source != "controlled":
        p.error("--layout enforcement requires --population-source controlled")

    datasets = [("CIFAR-10", "cifar10_pretrained"), ("DBpedia", "dbpedia")]
    compact = args.layout == "enforcement"
    columns = 2 if compact else 4
    size = (3.45, 2.2) if compact else (9.8, 3.6)
    fig, axes = plt.subplots(2, columns, figsize=size, sharex=True, sharey=True,
                             gridspec_kw={"hspace": .18, "wspace": .12} if compact else None)

    for row, (nice, tag) in enumerate(datasets):
        pooled, conditions = load_conditions(
            Path(args.results_dir), args.scale, tag, args.population_source)
        conditions = conditions_for_layout(conditions, args.layout, args.enforced)
        for col, (key, label) in enumerate(conditions):
            _panel(axes[row][col], pooled[key],
                   title=label if row == 0 else None,
                   ylabel=f"{nice}\nTPR" if col == 0 else None, compact=compact)

    for ax in axes[1]:
        ax.set_xlabel("FPR", fontsize=6.6 if compact else 11, labelpad=1.5 if compact else 4)
    legend_handles = [
        Line2D([0], [0], color=GROUP_COLOR[g], ls=GROUP_STYLE[g], lw=1.3 if compact else 1.8,
               label=(f"{g} tertile" if compact else g))
        for g in GROUP_ORDER
    ]
    if compact:
        fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=6.4, frameon=False,
                   bbox_to_anchor=(0.53, 0.985), handlelength=2.2, columnspacing=1.2, borderaxespad=0)
        fig.subplots_adjust(left=.15, right=.99, bottom=.12, top=.9)
    else:
        fig.legend(handles=legend_handles, loc="lower center", ncol=3,
                   fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.002))
        fig.tight_layout(rect=(0, 0.015, 1, 1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    pdf_out = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(pdf_out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}")
    print(f"wrote {pdf_out}")


if __name__ == "__main__":
    main()

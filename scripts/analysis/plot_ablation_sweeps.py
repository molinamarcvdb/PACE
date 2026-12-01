"""Appendix figure: EMNIST test accuracy against epsilon_max, q and n (K = n/5).

Reads the summary written by analyze_ablation_sweeps.py --json and draws one
row of three panels. Lines are mean over seeds, bands +- one sample s.d.
Population calibration is drawn with hollow markers because it breaks the
cap. The eps sweep has no noiseless arm (it does not depend on eps); the
non-private reference there is the q = 0.5 noiseless run, and the q panel
takes its q = 0.5 private points from the eps = 10 runs. Usage:

  plot_ablation_sweeps.py --summary results/ablation_sweeps_20261112/summary.json --out figures/ablation_sweeps
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_cost_scaling import INK2, MUTED, style

BLUE, ORANGE = "#2a78d6", "#eb6834"
ARMS = {  # colour, marker, line style, hollow, label
    "noiseless": (MUTED, None, (0, (3, 2)), False, "Non-private"),
    "population": (ORANGE, "^", "-", True, "Population cal. (breaks cap)"),
    "pace_fixed": (BLUE, "s", (0, (1.2, 1.2)), True, "PACE, fixed noise"),
    "pace_recal": (BLUE, "o", "-", False, "PACE, recalibration"),
}
PANELS = [("eps", r"$\varepsilon_{\max}$", "log"), ("q", r"$q$", "linear"),
          ("nK", r"$n$ ($K=n/5$)", "linear")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = json.load(open(args.summary))
    style()
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.5), sharey=True)
    for ax, (sweep, label, scale) in zip(axes, PANELS):
        for arm, (colour, marker, ls, hollow, name) in ARMS.items():
            pts = sorted((r["value"], r["acc"], r["sd"]) for r in rows if r["sweep"] == sweep and r["arm"] == arm)
            if sweep == "q" and arm != "noiseless":  # q = 0.5 is the eps sweep's default point
                pts = sorted(pts + [(.5, r["acc"], r["sd"]) for r in rows
                                    if r["sweep"] == "eps" and r["value"] == 10 and r["arm"] == arm])
            if sweep == "eps" and arm == "noiseless":
                ref = [r for r in rows if r["sweep"] == "q" and r["value"] == .5 and r["arm"] == arm]
                if ref:
                    ax.axhline(ref[0]["acc"], color=colour, ls=ls, lw=1, label=name)
                continue
            if not pts:
                continue
            x, y, sd = map(np.array, zip(*pts))
            ax.fill_between(x, y - sd, y + sd, color=colour, alpha=.12, lw=0)
            ax.plot(x, y, color=colour, ls=ls, lw=1.2 if arm == "pace_recal" else 1, label=name,
                    marker=marker, ms=2.6, mew=.7, mfc="white" if hollow else colour)
        ax.set_xscale(scale)
        if sweep == "eps":
            ax.set_xticks([1, 4, 16]); ax.set_xticklabels(["1", "4", "16"])
            ax.minorticks_off()
        elif sweep == "q":
            ax.set_xticks([.1, .5, 1]); ax.set_xticklabels([".1", ".5", "1"])
        else:
            ax.set_xticks([500, 1500, 2800])
            ax.set_xticklabels(["500", "1.5k", "2.8k"])
        ax.set_xlabel(label)
        ax.set_ylim(0, 75)
    axes[0].set_ylabel("Test acc. (%)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.0), handlelength=2.2,
               columnspacing=1.2, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, .79), w_pad=.4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.02)
    fig.savefig(args.out.with_suffix(".png"), bbox_inches="tight", pad_inches=.02, dpi=200)


if __name__ == "__main__":
    main()

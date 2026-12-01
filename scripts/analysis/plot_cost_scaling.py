"""PACE release cost against update size p (Rust bench, one machine per privatiser).

Reads the bench JSONL (one line per (m, d, rep)) and draws three compact log-log
panels against p: release time after the last upload, client upload time and
upload size per client (equal to each member's intake per release, so not
drawn twice). Model sizes used in the paper are marked; a dashed guide shows
growth proportional to p. Usage:

  plot_cost_scaling.py --bench results/.../bench_large.jsonl --out figures/cost_scaling [--note "local preview"]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SERIES = {8: ("#2a78d6", "o", "$m=8$"), 32: ("#eb6834", "s", "$m=32$")}
MODELS = [(45_054, None), (62_218, "CNN, MobileNet"), (494_594, "Gemma LoRA")]  # 45k and 62k share a label


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6, "axes.titlesize": 6.2, "axes.labelsize": 6,
        "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 5.8,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": .5, "axes.axisbelow": True, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.facecolor": "white"})


def params(x, _pos=None):
    return f"{x/1e6:g}M" if x >= 1e6 else f"{x/1e3:g}k"


def load(path):
    rows = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        rows[(r["m"], r["d"])].append(r)
    return rows


def series(rows, m, key):
    ds = sorted(d for mm, d in rows if mm == m)
    vals = [np.median([key(r) for r in rows[(m, d)]]) for d in ds]
    return np.array(ds), np.array(vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output path without extension")
    ap.add_argument("--note", default="", help="small label in the corner, e.g. 'local preview'")
    args = ap.parse_args()
    style()
    rows = load(args.bench)
    ms = sorted({m for m, _ in rows})
    panels = [("Release", "s", lambda r: r["post_upload_estimate_ms"] / 1e3),
              ("Client time", "ms", lambda r: r["client_ms_median"]),
              ("Upload size", "MiB", lambda r: r["upload_kib"] / 1024)]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.45, 1.12), gridspec_kw={"wspace": .5})
    xs_all = sorted({d for _, d in rows})
    lo, hi = xs_all[0] / 1.4, xs_all[-1] * 1.4
    for k, (ax, (title, unit, key)) in enumerate(zip(axes, panels)):
        for m in ms:
            color, marker, label = SERIES.get(m, (INK2, "^", f"$m={m}$"))
            x, y = series(rows, m, key)
            ax.plot(x, y, color=color, lw=1.0, marker=marker, ms=2.4, mec="white", mew=.4, label=label,
                    zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ticks = [t for t in (1e3, 1e4, 1e5, 1e6) if lo <= t <= hi]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(params))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"({'abc'[k]}) {title}", loc="left", color=INK, pad=2)
        ax.set_ylabel(unit, labelpad=1)
        ax.set_xlabel("$p$", labelpad=1)
        ax.tick_params(axis="both", pad=1)
        if k == 0:  # guide: growth proportional to p through the largest m=8 point
            x8, y8 = series(rows, ms[0], key)
            guide = np.array([lo, hi])
            ax.plot(guide, y8[-1] * guide / x8[-1], color=MUTED, lw=.55, ls=(0, (3, 2)), zorder=2)
        ymin, ymax = ax.get_ylim()
        for p, name in MODELS:
            if lo <= p <= hi:
                ax.axvline(p, color=MUTED, lw=.45, ls=(0, (1.5, 1.5)), zorder=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .97), ncol=len(labels),
               handlelength=1.5, columnspacing=1.2, handletextpad=.4, borderaxespad=0)
    if args.note:
        fig.text(.995, 1.0, args.note, ha="right", va="bottom", fontsize=5.5, color=MUTED)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", bbox_inches="tight", pad_inches=.02)
    print("wrote", f"{args.out}.pdf")


if __name__ == "__main__":
    main()

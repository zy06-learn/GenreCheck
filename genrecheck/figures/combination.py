"""Figure 3 and its appendix version: settings of the router and the cascade against the frontier of the single verifiers.

  python -m genrecheck.figures.combination --results results/rq4 --out results/figures/rq4_curves.pdf
  python -m genrecheck.figures.combination --results results/rq4 --out results/figures/rq4_curves_all.pdf \
      --genres news papers reports web meetings interviews dialogue narrative
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from genrecheck.analysis.common import TOL

BLUE, ORANGE, GRAY = "#3775BA", "#E08A3C", "#CFCECE"
ROWS = {"other": "Other genres", "own": "Own labels"}  # labels that the combination was trained with


def panel(ax, front, curves, summary, limits):
    """one genre and one source of labels"""
    latency, best = front.latency_ms.values, np.maximum.accumulate(front.bacc.values)
    xs, ys = np.r_[latency, latency.max() * 3], np.r_[best, best[-1]]
    ax.fill_between(xs, ys - TOL, ys, step="post", color=GRAY, alpha=0.6, lw=0, zorder=1)
    ax.step(xs, ys, where="post", color="black", lw=1.0, zorder=3)
    cascade = curves[curves.method == "cascade"]
    router = curves[curves.method == "router"].sort_values("latency_ms")
    ax.scatter(cascade.latency_ms, cascade.bacc, s=7, color=ORANGE, alpha=0.8, lw=0, zorder=4)
    ax.plot(router.latency_ms, router.bacc, "-o", color=BLUE, ms=2.2, lw=0.8, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(latency.min() * 0.6, latency.max() * 3)
    ax.set_ylim(*limits)
    transfers = summary.set_index("method").transfers
    ax.text(0.97, 0.04, "  ".join(f"{k} {'✓' if transfers[m] else '✗'}" for k, m in (("R", "router"), ("C", "cascade"))),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, family="DejaVu Sans")
    ax.tick_params(labelsize=6.5, length=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/rq4")
    ap.add_argument("--genres", nargs="+", default=["papers", "reports", "meetings", "dialogue"], help="multiple of four")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    frontier, curves, summary = (pd.read_csv(Path(args.results) / f"{k}.csv") for k in ("frontier", "curves", "summary"))
    curves = curves[~curves.one_verifier]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
    blocks = len(args.genres) // 4
    fig, axes = plt.subplots(2 * blocks, 4, figsize=(6.3, 2.75 * blocks + 0.25 * (blocks == 1)))
    for k, g in enumerate(args.genres):
        front = frontier[frontier.held_out == g].sort_values("latency_ms")
        mine = curves[curves.held_out == g]
        limits = min(front.bacc.cummax().min(), mine.bacc.min()) - 3, max(front.bacc.max(), mine.bacc.max()) + 2
        for r, (labels, name) in enumerate(ROWS.items()):
            ax = axes[2 * (k // 4) + r, k % 4]
            panel(ax, front, mine[mine.trained_on == labels],
                  summary[(summary.held_out == g) & (summary.trained_on == labels)], limits)
            if r == 0:
                ax.set_title("Narratives" if g == "narrative" else g.capitalize(), fontsize=7.5)
            if k % 4 == 0:
                ax.set_ylabel(f"{name}\nBAcc (%)", fontsize=7)
    fig.supxlabel("Latency per target (ms, log scale)", fontsize=7, y=0.075 if blocks == 1 else 0.04)
    handles = [Line2D([], [], color="black", lw=1.0, label="Frontier of single verifiers"),
               Patch(color=GRAY, alpha=0.6, label=f"Within {TOL:.0f} points below"),
               Line2D([], [], color=BLUE, marker="o", ms=2.5, lw=0.8, label="Router settings"),
               Line2D([], [], color=ORANGE, marker="o", ms=3, lw=0, label="Cascade settings")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.4, rect=(0, 0.085 if blocks == 1 else 0.045, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()

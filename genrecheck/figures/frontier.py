"""Figure 2: BAcc and latency of the verifiers, and the frontier, on all genres and in three genres.

  python -m genrecheck.figures.frontier --results results/rq1 --out results/figures/rq1_frontier.pdf
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

PURPLE, BLUE, ORANGE = "#483e8c", "#1b76d2", "#bd5935"
STYLES = {"Qwen3.5-9B": ("*", PURPLE), "Bespoke-MiniCheck-7B": ("D", BLUE), "FactCG": ("v", BLUE),
          "AlignScore-large": ("^", BLUE), "HHEM-2.1-Open": ("P", BLUE), "InFusE": ("s", BLUE),
          "SummaC-Conv": ("o", ORANGE), "FactCC": ("X", ORANGE), "ROUGE-L": ("<", ORANGE)}
PANELS = {"all": "All genres", "papers": "Papers", "web": "Web", "narrative": "Narratives"}
XMAX = 21000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/rq1")
    ap.add_argument("--metric", choices=["bacc", "auroc"], default="bacc")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    name, top = {"bacc": ("BAcc (%)", 76), "auroc": ("AUROC (%)", 88)}[args.metric]
    plt.rcParams.update({"font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10,
                         "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    r = pd.read_csv(Path(args.results) / "frontier.csv").query("metric == @args.metric")
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.58), sharey=True, sharex=True)
    fig.subplots_adjust(left=.085, right=.99, top=.905, bottom=.37, wspace=.115)
    for ax, (setting, title) in zip(axes, PANELS.items()):
        x = r[r.setting == setting].set_index("verifier").loc[list(STYLES)]
        front = x[x.on_frontier].sort_values("latency_ms")
        ax.set_xscale("log")
        ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1k", "10k"])
        ax.minorticks_off()
        ax.set_xlim(1.6, XMAX)
        ax.set_yticks(range(50, top, 5))
        ax.set_ylim(48, top)
        ax.tick_params(length=2, pad=2, width=.65)
        ax.grid(color="#cccccc", linestyle=(0, (3, 3)), lw=.45)
        ax.set_axisbelow(True)
        ax.step([*front.latency_ms, XMAX], [*front.quality, front.quality.max()], where="post", lw=.85, color="black")
        for v, (marker, color) in STYLES.items():
            z = x.loc[v]
            ax.plot(z.latency_ms, z.quality, marker=marker, ls="none", ms=5.2 if marker == "*" else 4.0, mec=color,
                    mew=.85, mfc=color if z.on_frontier else "white", zorder=3)
        ax.set_title(f"{title} ({len(front)}/{len(x)})", pad=4)
    axes[0].set_ylabel(name, labelpad=2)
    fig.text(.52, .235, "Latency per target (ms, log scale)", ha="center", fontsize=9.5)
    handles = [Line2D([], [], marker=m, ls="none", color=c, ms=6 if m == "*" else 5, label=v)
               for v, (m, c) in STYLES.items()]
    handles.append(Line2D([], [], color="black", lw=.85, label="Frontier"))
    handles += [Line2D([], [], marker="o", ls="none", color="black", ms=5, mfc=fill, label=label)
                for fill, label in (("black", "On frontier"), ("white", "Off frontier"))]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, borderaxespad=0, columnspacing=1.45,
               handlelength=1.2, handletextpad=.4, labelspacing=.32)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=.025)


if __name__ == "__main__":
    main()

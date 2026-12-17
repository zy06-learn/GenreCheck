"""Genre vs whole natural benchmark, one panel per genre (analysis v15). Usage: plot_lm_v14.py ANALYSIS_DIR FIG_DIR"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

A, F = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42})
G = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GL = ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"]
V = ["SummaC-Conv", "InFusE", "AlignScore-large", "Bespoke-MiniCheck-7B", "FactCG", "FactCC, chunked",
     "HHEM-2.1-Open", "Qwen3.5-9B", "Claude Sonnet 5.5", "ROUGE-L"]
MK = dict(zip(V, ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<"]))
COL = dict(zip(V, plt.get_cmap("tab10").colors))
lv = pd.read_csv(A / "nat_values.csv")
ls = pd.read_csv(A / "nat_summary.csv").set_index(["genre", "metric"])

for m, lab, lim in [("auroc", "AUROC", (50, 92)), ("bacc", "BAcc", (48, 84))]:
    fig, axs = plt.subplots(2, 4, figsize=(6.8, 4.5), sharex=True, sharey=True)
    for ax, g, gl in zip(axs.flat, G, GL):
        x = lv[(lv.genre == g) & (lv.metric == m)].set_index("verifier")
        ax.plot(lim, lim, ls="--", lw=0.6, color="0.5")
        s = ls.loc[(g, m)]
        xs = np.array(lim)
        ax.plot(xs, s.slope * xs + s.intercept, lw=0.9, color="0.2")
        for v in V:
            if v not in x.index:
                continue
            r = x.loc[v]
            ax.scatter(r.overall_value, r.genre_value, marker=MK[v], s=22, lw=0.8, edgecolor=COL[v],
                       facecolor=COL[v] if r.d_sig else "none", zorder=3)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_title(gl, pad=2)
        ax.text(0.04, 0.96, f"shift {s.mean_shift:+.1f}\nslope {s.slope:.2f}\n" + r"$\tau$ " + f"{s.tau:.2f}",
                transform=ax.transAxes, va="top", fontsize=6.3)
        ax.grid(alpha=0.2, lw=0.4)
    for ax in axs[1]:
        ax.set_xlabel(f"{lab}, all genres")
    for ax in axs[:, 0]:
        ax.set_ylabel(f"{lab}, genre")
    h = [Line2D([], [], marker=MK[v], ls="", color=COL[v], markersize=4.5, label=v.replace(", chunked", "")) for v in V]
    h += [Line2D([], [], ls="--", color="0.5", lw=0.6, label="Same as all genres"),
          Line2D([], [], color="0.2", lw=0.9, label="Fit over verifiers")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.3, h_pad=1.4)
    fig.savefig(F / f"rq1_nat_scatter_{m}.pdf"); plt.close(fig)
print("->", F)

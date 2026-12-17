"""Quality-latency frontier per setting (natural), in the style of the genre scatter figures. Usage: A METRIC OUT"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
A, M, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42})
ST = ["all", "news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
TT = ["All genres", "News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"]
# same markers and colours as the genre scatter figures (Claude has no local latency and is not drawn)
V = ["SummaC-Conv", "InFusE", "AlignScore-large", "Bespoke-MiniCheck-7B", "FactCG", "FactCC, chunked",
     "HHEM-2.1-Open", "Qwen3.5-9B", "Claude Sonnet 5.5", "ROUGE-L"]
MK = dict(zip(V, ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<"]))
COL = dict(zip(V, plt.get_cmap("tab10").colors))
VD = [v for v in V if v != "Claude Sonnet 5.5"]
lab = "AUROC" if M == "auroc" else "BAcc"
lim = (50, 88) if M == "auroc" else (48, 82)
r = pd.read_csv(A / "frontier_natural.csv")
r = r[r.metric == M]
fig, axs = plt.subplots(3, 3, figsize=(6.8, 6.4), sharey=True)
for ax, st, tt in zip(axs.flat, ST, TT):
    x = r[r.setting == st].set_index("verifier")
    f = x[x.on_frontier].sort_values("latency_ms")
    xr = (x.latency_ms.min() / 1.6, x.latency_ms.max() * 1.6)
    ax.step(list(f.latency_ms) + [xr[1]], list(f.quality) + [f.quality.max()], where="post", lw=0.9, color="0.2", zorder=2)
    for v in VD:
        z = x.loc[v]
        ax.scatter(z.latency_ms, z.quality, marker=MK[v], s=22, lw=0.8, edgecolor=COL[v],
                   facecolor=COL[v] if z.on_frontier else "none", zorder=3)
    ax.set_xscale("log"); ax.set_xlim(xr); ax.set_ylim(lim)
    ax.set_title(tt, pad=2)
    ax.text(0.04, 0.96, f"on frontier: {int(x.on_frontier.sum())} of {len(x)}", transform=ax.transAxes, va="top", fontsize=6.3)
    ax.grid(alpha=0.2, lw=0.4)
for ax in axs[-1]:
    ax.set_xlabel("ms per target (log scale)")
for ax in axs[:, 0]:
    ax.set_ylabel(lab)
h = [Line2D([], [], marker=MK[v], ls="", color=COL[v], markersize=4.5, label=v.replace(", chunked", "")) for v in VD]
h += [Line2D([], [], color="0.2", lw=0.9, label="Frontier"),
      Line2D([], [], marker="o", ls="", markerfacecolor="0.4", markeredgecolor="0.4", markersize=4.5, label="On the frontier"),
      Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="0.4", markersize=4.5, label="Off the frontier")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.3, h_pad=1.2)
fig.savefig(OUT); print("->", OUT)

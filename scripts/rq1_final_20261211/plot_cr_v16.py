"""Quality against parameters for the three model-size ladders, all genres and each genre (natural). Usage: A OUT"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
A, OUT = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "pdf.fonttype": 42})
G = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GL = ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"]
GC = dict(zip(G, ["#1f77b4", "#2ca02c", "#17becf", "#9467bd", "#ff7f0e", "#d62728", "#e377c2", "#8c564b"]))
LAD = [("Qwen3.5", ["judge-qwen3.5-2b-aggrefact", "judge-qwen3.5-4b-aggrefact", "judge-qwen3.5-9b-aggrefact"], ["2B", "4B", "9B"]),
       ("AlignScore", ["alignscore-base", "alignscore-large"], ["164M", "408M"]),
       ("MiniCheck", ["minicheck-rbta", "minicheck-dbta", "minicheck-ft5", "minicheck-bespoke7b"], ["355M", "", "783M", "7B"])]
v = pd.read_csv(A / "compute_return_values.csv")
fig, axs = plt.subplots(2, 3, figsize=(6.8, 4.6), sharey="row")
for j, (name, cs, labs) in enumerate(LAD):
    for i, m in enumerate(["auroc", "bacc"]):
        ax = axs[i, j]
        for st, col, lw, lab in [(g, GC[g], 0.9, gl) for g, gl in zip(G, GL)] + [("all", "k", 2.0, "All genres")]:
            x = v[(v.setting == st) & v.config.isin(cs)].set_index("config").loc[cs]
            ax.plot(np.log2(x.params), x[m], marker="o", ms=2.5, lw=lw, color=col, label=lab, zorder=3 if st == "all" else 2)
        ax.set_xticks(np.log2(v.set_index("config").loc[cs].params.drop_duplicates().values))
        ax.set_xticklabels(labs, rotation=0)
        ax.grid(alpha=0.2, lw=0.4)
        if i == 0:
            ax.set_title(name)
        if i == 1:
            ax.set_xlabel("Parameters")
        if j == 0:
            ax.set_ylabel(m.upper() if m == "auroc" else "BAcc")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=9, frameon=False, bbox_to_anchor=(0.5, -0.005), columnspacing=0.8, handlelength=1.4)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT); print("->", OUT)

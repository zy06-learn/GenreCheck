"""Rank-change figure from analysis v13: rank by AUROC (top) and BAcc (bottom), natural vs each genre at equal length."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
A, OUT = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
G = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GL = ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"]
o = pd.read_csv(A / "overall.csv").set_index("verifier")
L = pd.read_csv(A / "length_gaps.csv")
fig, axs = plt.subplots(2, 1, figsize=(6.8, 5.4))
cmap = plt.get_cmap("tab10")
for ax, m, lab in zip(axs, ["auroc", "bacc"], ["Rank by AUROC", "Rank by BAcc"]):
    order = o[m].sort_values(ascending=False).index.tolist()
    R = pd.DataFrame(index=order)
    R["Natural"] = o[m].rank(ascending=False)
    for g, gl in zip(G, GL):
        R[gl] = L[L.genre == g].set_index("verifier")[m].rank(ascending=False)
    cols = ["Natural"] + GL
    for i, v in enumerate(order):
        ax.plot(range(len(cols)), R.loc[v, cols], marker="o", ms=3, lw=1.0, color=cmap(i % 10))
        ax.text(-0.15, R.loc[v, "Natural"], v.replace("FactCC, chunked", "FactCC"), ha="right", va="center", fontsize=5.8, color=cmap(i % 10))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols); ax.invert_yaxis()
    ax.set_yticks(range(1, len(order) + 1)); ax.set_ylabel(lab); ax.set_xlim(-2.6, len(cols) - 0.7)
    ax.grid(alpha=0.25, lw=0.4, axis="x")
fig.tight_layout(); fig.savefig(OUT); print("->", OUT)

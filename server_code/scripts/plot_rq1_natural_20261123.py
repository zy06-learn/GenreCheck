"""Figures for RQ1 on natural data, from numbers.json of scripts/analyze_rq1_natural_20261123.py.

Usage: python3 scripts/plot_rq1_natural_20261123.py NUMBERS_JSON OUT_DIR
"""
import json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

num = json.load(open(sys.argv[1]))
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GL = [g.capitalize() for g in GENRES]
VER = {"summac-zs-vitc-fullread": "SummaC-ZS", "alignscore-large": "AlignScore-L", "minicheck-ft5": "MiniCheck-FT5",
       "factcg-official": "FactCG", "hhem-2.1-open": "HHEM-2.1", "infuse": "InFusE"}
BINS = ["<=512", "512-1K", "1-2K", "2-4K", "4-8K", ">8K"]
A1, A2, A5, A7 = num["A1"], num["A2"], num["A5"], num["A7"]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
MK = ["o", "s", "^", "D", "v", "P"]
COL = [str(c) for c in (0.0, 0.15, 0.3, 0.45, 0.6, 0.72)]
f2 = lambda x: f"{x:.2f}".lstrip("0")

# 1: AUROC per genre with cluster-bootstrap intervals
fig, ax = plt.subplots(figsize=(6.6, 2.5))
for i, (v, name) in enumerate(VER.items()):
    xs = np.arange(8) + (i - 2.5) * 0.11
    ys = np.array([A1[v][g]["auroc"] for g in GENRES])
    lo = ys - np.array([A1[v][g]["auroc_ci"][0] for g in GENRES])
    hi = np.array([A1[v][g]["auroc_ci"][1] for g in GENRES]) - ys
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt=MK[i], ms=3.3, lw=0.7, capsize=1.3, color=COL[i],
                mfc="white" if i % 2 else COL[i], label=name)
ax.set_xticks(range(8), GL)
for x in (3.5, 6.5):
    ax.axvline(x, color="0.85", lw=0.6)
ax.set_ylabel("AUROC")
ax.legend(ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=6.5, handletextpad=0.2)
fig.tight_layout(); fig.savefig(OUT / "fig_auroc_genre.pdf"); plt.close(fig)

# 2: genre x source-length AUROC
fig, axes = plt.subplots(2, 3, figsize=(6.8, 4.3), sharex=True, sharey=True)
for ax, (v, name) in zip(axes.flat, VER.items()):
    M = np.full((8, len(BINS)), np.nan)
    for i, g in enumerate(GENRES):
        for j, b in enumerate(BINS):
            if f"{g}|{b}" in A2[v]:
                M[i, j] = A2[v][f"{g}|{b}"]["auroc"]
    ax.imshow(np.ma.masked_invalid(M), cmap="Greys_r", vmin=0.45, vmax=0.95, aspect="auto")
    for i in range(8):
        for j in range(len(BINS)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f2(M[i, j]), ha="center", va="center", fontsize=5.5,
                        color="white" if M[i, j] < 0.7 else "black")
    ax.set_title(name, fontsize=8)
    ax.set_xticks(range(len(BINS)), [b.replace("<=", "≤") for b in BINS], rotation=45, fontsize=6)
    ax.set_yticks(range(8), GL, fontsize=6.5)
fig.tight_layout(); fig.savefig(OUT / "fig_length_heatmap.pdf"); plt.close(fig)

# 3: TPR / TNR at the pooled threshold
fig, axes = plt.subplots(1, 6, figsize=(6.9, 2.1), sharey=True)
for ax, (v, name) in zip(axes, VER.items()):
    ax.plot(range(8), [A5[v][g]["tpr"] for g in GENRES], "o-", color="0.15", ms=2.5, lw=0.8, label="TPR")
    ax.plot(range(8), [A5[v][g]["tnr"] for g in GENRES], "s--", color="0.5", ms=2.5, lw=0.8, mfc="white", label="TNR")
    ax.set_title(name, fontsize=7); ax.set_xticks(range(8), [g[:4] for g in GENRES], rotation=90, fontsize=6)
    ax.set_ylim(0, 1.02)
axes[0].set_ylabel("rate at pooled threshold")
axes[0].legend(frameon=False, fontsize=6, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "fig_tpr_tnr.pdf"); plt.close(fig)

# 4: rank agreement between genres
tau = np.array([[num["A4"]["tau_matrix"][b][a] for b in GENRES] for a in GENRES])
fig, ax = plt.subplots(figsize=(3.1, 2.7))
ax.imshow(tau, cmap="Greys", vmin=-1, vmax=1)
for i in range(8):
    for j in range(8):
        ax.text(j, i, f"{tau[i,j]:.2f}", ha="center", va="center", fontsize=5.5,
                color="white" if tau[i, j] > 0.3 else "black")
ax.set_xticks(range(8), [g[:4] for g in GENRES], rotation=90, fontsize=6.5)
ax.set_yticks(range(8), GL, fontsize=6.5)
ax.spines[:].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "fig_rank_tau.pdf"); plt.close(fig)

# 5: quality vs time per genre
fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.3), sharey=True, sharex=True)
for ax, g, gl in zip(axes.flat, GENRES, GL):
    for i, (v, name) in enumerate(VER.items()):
        if g in A7[v]:
            ax.scatter(A7[v][g]["ms_per_target"], A1[v][g]["auroc"], marker=MK[i], s=13, color=COL[i],
                       facecolors="white" if i % 2 else COL[i], label=name)
    ax.set_xscale("log"); ax.set_title(gl, fontsize=7.5)
for ax in axes[1]:
    ax.set_xlabel("ms per target")
for ax in axes[:, 0]:
    ax.set_ylabel("AUROC")
axes[0, 0].legend(frameon=False, fontsize=5, loc="lower right", handletextpad=0.1)
fig.tight_layout(); fig.savefig(OUT / "fig_quality_cost.pdf"); plt.close(fig)

print("figures ->", OUT)

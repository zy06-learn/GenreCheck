"""Figures for RQ1 results from the v4 analysis outputs. Usage: python3 plot_rq1_v4.py ANALYSIS_DIR FIG_DIR"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

A, F = Path(sys.argv[1]), Path(sys.argv[2])
F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GLAB = ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"]
GCOL = dict(zip(GENRES, ["#1f77b4", "#2ca02c", "#17becf", "#9467bd", "#ff7f0e", "#d62728", "#e377c2", "#8c564b"]))
FAM = {"ROUGE-L": "Lexical baseline", "Claude Sonnet 5.5": "Prompted LLM judge"}
FCOL = {"Fine-tuned checker": "#1f77b4", "Prompted LLM judge": "#d62728", "Lexical baseline": "#7f7f7f"}
fam = lambda v: FAM.get(v, "Prompted LLM judge" if v.startswith("Qwen") else "Fine-tuned checker")

o = pd.read_csv(A / "overall.csv")
g = pd.read_csv(A / "genre_gaps.csv")
L = pd.read_csv(A / "length_gaps.csv")
ORDER = o.sort_values("bacc", ascending=False).verifier.tolist()

# 1. quality vs latency
fig, ax = plt.subplots(figsize=(3.3, 2.4))
loc = o[o.lat.notna()]
for f_, x in loc.groupby(loc.verifier.map(fam)):
    ax.errorbar(x.lat, x.bacc, yerr=[x.bacc - x.bacc_lo, x.bacc_hi - x.bacc], fmt="o", ms=3.5, lw=0.8,
                color=FCOL[f_], label=f_)
for _, r in loc.iterrows():
    ax.annotate(r.verifier, (r.lat, r.bacc), xytext=(3, 2), textcoords="offset points", fontsize=5.5)
ax.set_xscale("log"); ax.set_xlabel("Latency (ms per target, log scale)"); ax.set_ylabel("BAcc")
ax.legend(frameon=False, loc="upper left"); ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout(); fig.savefig(F / "rq1_quality_latency.pdf"); plt.close(fig)

# 2. heatmaps of genre gaps (BAcc and E)
def heat(ax, metric, rows, scale, title):
    M = np.full((len(rows), len(GENRES)), np.nan); S = np.zeros_like(M, bool)
    for i, v in enumerate(rows):
        for j, gg in enumerate(GENRES):
            x = g[(g.verifier == v) & (g.genre == gg)]
            if len(x) and pd.notna(x.iloc[0]["d_" + metric]):
                M[i, j] = x.iloc[0]["d_" + metric]; S[i, j] = bool(x.iloc[0].get("d_" + metric + "_sig", False) is True)
    im = ax.imshow(M, cmap="RdBu", vmin=-scale, vmax=scale, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(GENRES)):
            if not np.isnan(M[i, j]):
                t = f"{M[i, j]:+.2f}" if metric == "E" else f"{100 * M[i, j]:+.0f}"
                ax.text(j, i, t, ha="center", va="center", fontsize=5.2,
                        fontweight="bold" if S[i, j] else "normal",
                        color="white" if abs(M[i, j]) > 0.55 * scale else ("black" if S[i, j] else "#555555"))
    ax.set_xticks(range(len(GENRES))); ax.set_xticklabels(GLAB, rotation=45, ha="right")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows); ax.set_title(title)
    return im

fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.2), gridspec_kw={"wspace": 0.55})
im = heat(axs[0], "bacc", ORDER, 0.12, r"$\Delta$BAcc (points, $\times$100)")
fig.colorbar(im, ax=axs[0], fraction=0.04, pad=0.02)
rows_e = [v for v in ORDER if v in set(loc.verifier)]
im = heat(axs[1], "E", rows_e, 3.0, r"$\Delta E$")
fig.colorbar(im, ax=axs[1], fraction=0.04, pad=0.02)
fig.savefig(F / "rq1_genre_gaps.pdf", bbox_inches="tight"); plt.close(fig)

# 3. error direction: dFNR vs dFPR
fig, ax = plt.subplots(figsize=(3.3, 2.6))
for gg, lab in zip(GENRES, GLAB):
    x = g[g.genre == gg]
    ax.scatter(100 * x.d_fnr, 100 * x.d_fpr, s=9, color=GCOL[gg], alpha=0.75, label=lab, lw=0)
ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
ax.plot([-60, 60], [60, -60], color="grey", lw=0.5, ls=":")
ax.set_xlabel(r"$\Delta$FNR (points; right = too strict)"); ax.set_ylabel(r"$\Delta$FPR (points; up = too lenient)")
ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper right", handletextpad=0.2, columnspacing=0.6)
ax.grid(alpha=0.25, lw=0.4); fig.tight_layout(); fig.savefig(F / "rq1_error_direction.pdf"); plt.close(fig)

# 4. raw vs length-controlled gaps (median over verifiers, with interquartile range)
fig, ax = plt.subplots(figsize=(3.3, 2.3))
for j, gg in enumerate(GENRES):
    raw = 100 * g[g.genre == gg].d_bacc; ctl = 100 * L[L.genre == gg].d_bacc.dropna()
    ax.plot([j - 0.15, j + 0.15], [raw.median(), ctl.median()], color="grey", lw=0.8, zorder=1)
    ax.errorbar(j - 0.15, raw.median(), yerr=[[raw.median() - raw.quantile(.25)], [raw.quantile(.75) - raw.median()]],
                fmt="o", ms=4, color="#1f77b4", lw=0.8, label="All lengths" if j == 0 else None)
    ax.errorbar(j + 0.15, ctl.median(), yerr=[[ctl.median() - ctl.quantile(.25)], [ctl.quantile(.75) - ctl.median()]],
                fmt="s", ms=4, color="#d62728", lw=0.8, label="Equal length" if j == 0 else None)
ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(len(GENRES))); ax.set_xticklabels(GLAB, rotation=45, ha="right")
ax.set_ylabel(r"$\Delta$BAcc (points)"); ax.legend(frameon=False, loc="upper left"); ax.grid(alpha=0.25, lw=0.4, axis="y")
fig.tight_layout(); fig.savefig(F / "rq1_length_control.pdf"); plt.close(fig)

# 5. rank changes by BAcc
cols = ["Natural"] + GLAB
ranks = pd.DataFrame(index=ORDER)
ranks["Natural"] = o.set_index("verifier").bacc.rank(ascending=False)
for gg, lab in zip(GENRES, GLAB):
    ranks[lab] = g[g.genre == gg].set_index("verifier").bacc.rank(ascending=False)
fig, ax = plt.subplots(figsize=(6.8, 2.8))
cmap = plt.get_cmap("tab20")
for i, v in enumerate(ORDER):
    ax.plot(range(len(cols)), ranks.loc[v, cols], marker="o", ms=3, lw=1.0, color=cmap(i % 20))
    ax.text(-0.15, ranks.loc[v, "Natural"], v, ha="right", va="center", fontsize=5.8, color=cmap(i % 20))
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols); ax.invert_yaxis()
ax.set_yticks(range(1, len(ORDER) + 1)); ax.set_ylabel("Rank by BAcc"); ax.set_xlim(-2.6, len(cols) - 0.7)
ax.grid(alpha=0.25, lw=0.4, axis="x"); fig.tight_layout(); fig.savefig(F / "rq1_rank_changes.pdf"); plt.close(fig)
print("figures ->", F)

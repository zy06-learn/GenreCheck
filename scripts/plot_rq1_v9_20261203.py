"""Figures for RQ1 (one configuration per method). v9 (2026-12-03): Qwen3.5-9B replaces Qwen3.8-27B (both 27B judges dropped);
label offsets for Bespoke-MiniCheck-7B and Qwen3.5-9B. Usage: python3 plot_rq1_v9_20261203.py ANALYSIS_DIR FIG_DIR"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

A, F = Path(sys.argv[1]), Path(sys.argv[2])
F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GLAB = ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"]
STYLE = {  # verifier -> (color, marker); colour-blind-safe palette, one style per verifier
    "SummaC-Conv": ("#999999", "v"), "InFusE": ("#a65628", "D"), "AlignScore-large": ("#e41a1c", "o"),
    "MiniCheck-FT5": ("#ff7f00", "s"), "Bespoke-MiniCheck-7B": ("#fdbf6f", "s"), "FactCG": ("#377eb8", "^"),
    "FactCC": ("#984ea3", "P"), "HHEM-2.1-Open": ("#4daf4a", "X"), "ROUGE-L": ("#000000", "*"),
    "Qwen3.5-9B": ("#f781bf", "h"), "Claude Sonnet 5.5": ("#1b9e77", "p")}
OFFSET = {"SummaC-Conv": (6, -2), "InFusE": (-6, 6), "AlignScore-large": (-8, 6), "MiniCheck-FT5": (6, -7),
          "FactCG": (-6, 4), "FactCC": (6, -3), "HHEM-2.1-Open": (6, 2), "ROUGE-L": (6, -2),
          "Bespoke-MiniCheck-7B": (6, -4), "Qwen3.5-9B": (-6, 4)}

o = pd.read_csv(A / "overall.csv")
g = pd.read_csv(A / "length_gaps.csv")  # genre values at equal length
for x in (o, g):
    x["verifier"] = x["verifier"].replace({"FactCC, chunked": "FactCC"})

# Figure 1: quality against latency, one marker per verifier, Pareto frontier of the local verifiers
fig, ax = plt.subplots(figsize=(3.4, 2.5))
loc = o[o.lat.notna()].sort_values("lat")
front, best = [], -1
for _, r in loc.iterrows():
    if r.bacc > best:
        front.append(r); best = r.bacc
ax.step([r.lat for r in front], [r.bacc for r in front], where="post", color="#bbbbbb", lw=1, ls="--", zorder=1,
        label="Pareto frontier")
for _, r in loc.iterrows():
    c, m = STYLE.get(r.verifier, ("#333333", "o"))
    ax.errorbar(r.lat, r.bacc, yerr=[[r.bacc - r.bacc_lo], [r.bacc_hi - r.bacc]], fmt=m, color=c, ms=6 if m != "*" else 9,
                mec="white", mew=0.5, lw=0.8, zorder=3)
    dx, dy = OFFSET.get(r.verifier, (6, 0))
    ax.annotate(r.verifier, (r.lat, r.bacc), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, color=c,
                ha="left" if dx > 0 else "right", va="center")
api = o[o.lat.isna()]
for _, r in api.iterrows():
    ax.axhline(r.bacc, color=STYLE.get(r.verifier, ("#1b9e77",))[0], lw=0.8, ls=":")
    ax.text(loc.lat.min(), r.bacc + 0.003, f"{r.verifier} (API; latency not comparable)", fontsize=6,
            color=STYLE.get(r.verifier, ("#1b9e77",))[0], va="bottom")
ax.set_xscale("log"); ax.set_xlabel("Latency (ms per target, log scale)"); ax.set_ylabel("BAcc")
ax.set_xlim(loc.lat.min() / 1.6, loc.lat.max() * 2.2)
ax.legend(frameon=False, loc="center left", fontsize=6.5); ax.grid(alpha=0.2, lw=0.4)
fig.tight_layout(); fig.savefig(F / "rq1_quality_latency.pdf"); plt.close(fig)

# Figure 2: direction of the errors at equal length: median change in FNR and FPR per genre (IQR over verifiers)
import numpy as np
fig, ax = plt.subplots(figsize=(6.4, 2.2))
xs = np.arange(len(GENRES)); w = 0.36
for k, (m, lab, col) in enumerate([("d_fnr", "FNR (supported rejected)", "#d6604d"), ("d_fpr", "FPR (unsupported accepted)", "#4393c3")]):
    med = [100 * g[g.genre == gg][m].median() for gg in GENRES]
    lo = [100 * g[g.genre == gg][m].quantile(.25) for gg in GENRES]; hi = [100 * g[g.genre == gg][m].quantile(.75) for gg in GENRES]
    ax.bar(xs + (k - 0.5) * w, med, w, color=col, label=lab, zorder=2)
    ax.errorbar(xs + (k - 0.5) * w, med, yerr=[np.array(med) - lo, np.array(hi) - med], fmt="none", ecolor="#333333", lw=0.7, capsize=2, zorder=3)
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(xs); ax.set_xticklabels(GLAB)
ax.set_ylabel("Change at equal length (points)"); ax.legend(frameon=False, ncol=2, loc="lower left", fontsize=6.5)
ax.grid(alpha=0.2, lw=0.4, axis="y"); fig.tight_layout(); fig.savefig(F / "rq1_error_direction.pdf"); plt.close(fig)

# Figure 3: rank by BAcc and by E on the natural distribution and in each genre at equal length
cols = ["Natural"] + GLAB
fig, axs = plt.subplots(2, 1, figsize=(6.4, 4.6))
for ax, m, title in [(axs[0], "bacc", "Rank by BAcc"), (axs[1], "E", "Rank by $E$")]:
    oo = o[o[m].notna()]
    order = oo.sort_values(m, ascending=False).verifier.tolist()
    ranks = pd.DataFrame(index=order)
    ranks["Natural"] = oo.set_index("verifier")[m].rank(ascending=False)
    for gg, lab in zip(GENRES, GLAB):
        ranks[lab] = g[(g.genre == gg) & g.verifier.isin(order)].set_index("verifier")[m].rank(ascending=False)
    for v in order:
        c, mk = STYLE.get(v, ("#333333", "o"))
        ax.plot(range(len(cols)), ranks.loc[v, cols], marker=mk, ms=5, lw=1.2, color=c, mec="white", mew=0.4)
        ax.text(-0.25, ranks.loc[v, "Natural"], v, ha="right", va="center", fontsize=6.5, color=c)
        ax.text(len(cols) - 0.75, ranks.loc[v, cols[-1]], v, ha="left", va="center", fontsize=6.5, color=c)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols); ax.invert_yaxis()
    ax.set_yticks(range(1, len(order) + 1)); ax.set_ylabel(title)
    ax.set_xlim(-2.4, len(cols) + 1.2); ax.grid(alpha=0.2, lw=0.4, axis="x")
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
fig.tight_layout(); fig.savefig(F / "rq1_rank_changes.pdf"); plt.close(fig)
print("figures ->", F)

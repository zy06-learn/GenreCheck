"""RQ4 figure and tables. Usage: RQ4_DIR FIG_DIR TEX_PREFIX"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

R, FIG, TEX = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42})
G = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GT = {"en": ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"],
      "zh": ["新闻", "论文", "报告", "网页", "会议", "访谈", "对话", "叙事"]}
V = ["SummaC-Conv", "InFusE", "AlignScore-large", "Bespoke-MiniCheck-7B", "FactCG", "FactCC, chunked",
     "HHEM-2.1-Open", "Qwen3.5-9B", "Claude Sonnet 5.5", "ROUGE-L"]
MK = dict(zip(V, ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<"]))
COL = dict(zip(V, plt.get_cmap("tab10").colors))
VD = [v for v in V if v != "Claude Sonnet 5.5"]
gr = pd.read_csv(R / "combos_genre.csv")
sm = pd.read_csv(R / "combos_summary.csv")
orc = pd.read_csv(R / "oracle.csv")
ng = pd.read_csv(R / "newgenre.csv")
ca = pd.read_csv(R / "cascades_all.csv")
cl = pd.read_csv(R / "claude_reference.csv").set_index("genre").claude_bacc
COMB = ["Global choice", "Global choice, fast", "Selection by genre", "Selection by genre, fast", "Selection by group",
        "Routing by genre and length", "Routing by genre and length, fast", "Routing with lexical coverage",
        "Routing with lexical coverage, fast", "Cascade"]
DRAW = {"Selection by genre": ("s", "k"), "Selection by genre, fast": ("s", "0.55"), "Selection by group": ("D", "k"),
        "Routing by genre and length": ("^", "k"), "Routing with lexical coverage": ("v", "k"), "Cascade": ("P", "k")}

# ------------------------------------------------------------------ figure
fig, axs = plt.subplots(2, 4, figsize=(6.8, 4.1), sharey=True)
for ax, g, tt in zip(axs.flat, G, GT["en"]):
    s = gr[(gr.genre == g) & gr.combo.str.startswith("single: ")].copy()
    s["v"] = s.combo.str.replace("single: ", "", regex=False)
    s = s.sort_values("latency_ms")
    fr, best = [], -1
    for _, r in s.iterrows():
        if r.bacc > best + 1e-9:
            fr.append(r); best = r.bacc
    fr = pd.DataFrame(fr)
    xr = (s.latency_ms.min() / 1.6, max(s.latency_ms.max(), gr[gr.genre == g].latency_ms.max()) * 1.6)
    ax.step(list(fr.latency_ms) + [xr[1]], list(fr.bacc) + [fr.bacc.max()], where="post", lw=0.9, color="0.2", zorder=2)
    for _, r in s.iterrows():
        ax.scatter(r.latency_ms, r.bacc, marker=MK[r.v], s=16, lw=0.7, edgecolor=COL[r.v], facecolor="none", zorder=3)
    for c, (m, col) in DRAW.items():
        r = gr[(gr.combo == c) & (gr.genre == g)].iloc[0]
        ax.scatter(r.latency_ms, r.bacc, marker=m, s=24, lw=0.6, color=col, edgecolor="k", zorder=4)
    ax.set_xscale("log"); ax.set_xlim(xr); ax.set_ylim(48, 82)
    ax.set_title(tt, pad=2); ax.grid(alpha=0.2, lw=0.4)
for ax in axs[-1]:
    ax.set_xlabel("ms per target (log scale)")
for ax in axs[:, 0]:
    ax.set_ylabel("BAcc")
h = [Line2D([], [], marker=MK[v], ls="", markeredgecolor=COL[v], markerfacecolor="none", markersize=4, label=v.replace(", chunked", "")) for v in VD]
h += [Line2D([], [], color="0.2", lw=0.9, label="Single-verifier frontier")]
h += [Line2D([], [], marker=m, ls="", color=col, markeredgecolor="k", markersize=4.5, label=c) for c, (m, col) in DRAW.items()]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.3, h_pad=1.0)
fig.savefig(FIG / "rq4_combinations.pdf"); plt.close(fig)

# ------------------------------------------------------------------ tables
f1 = lambda x: "--" if pd.isna(x) else f"{x:.1f}".replace("-0.0", "0.0")
neg = lambda s: s.replace("-", "$-$")
iv = lambda lo, hi: f"[{neg(f1(lo))}, {neg(f1(hi))}]"
sg = lambda x: neg(f"{x:+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0"))
short = lambda v: v.replace("Bespoke-MiniCheck-7B", "Bespoke-7B").replace("AlignScore-large", "AlignScore-l").replace("HHEM-2.1-Open", "HHEM-2.1")
CN = {"en": {c: c for c in COMB}, "zh": {
    "Global choice": "全局选择", "Global choice, fast": "全局选择（快速）", "Selection by genre": "按体裁选择",
    "Selection by genre, fast": "按体裁选择（快速）", "Selection by group": "按迁移组选择",
    "Routing by genre and length": "按体裁和长度路由", "Routing by genre and length, fast": "按体裁和长度路由（快速）",
    "Routing with lexical coverage": "加词汇覆盖路由", "Routing with lexical coverage, fast": "加词汇覆盖路由（快速）",
    "Cascade": "级联"}}
SET = {"en": {"all": "All genres", "L1 low density": "L1 lowest density third", "L2 span above median": "L2 span above median",
              "I1 low coverage": "I1 lowest coverage third", "I2 target needs context": "I2 target needs context",
              "I2 all source units": "I2 all source units need context", "I3 derived": "I3 derived numbers"},
       "zh": {"all": "全部体裁", "L1 low density": "L1 密度最低三分之一", "L2 span above median": "L2 跨度高于中位数",
              "I1 low coverage": "I1 覆盖最低三分之一", "I2 target needs context": "I2 目标句需要上下文",
              "I2 all source units": "I2 来源单元全部需要上下文", "I3 derived": "I3 推导出的数字"}}
CAP = {"en": {
  "oracle": "Complementarity of the nine local verifiers (BAcc points, RQ1 decisions). Oracle: each target counted as correct when any verifier judges it correctly, an upper bound rather than a method. Best: the best single verifier on the set; Gap: oracle minus best, with its 95\\% interval; None and All: share of targets that no verifier and every verifier judges correctly (\\%); Claude: Claude Sonnet 5.5 for comparison.",
  "summ": "Combinations of the nine local verifiers against the global choice (BAcc points; every choice fit on the training folds). Worst: worst-genre BAcc with its 95\\% interval; $\\Delta$: change in worst-genre BAcc from the global choice, with its interval; Front.: genres in which the combination lies on or beyond the single-verifier frontier (in brackets: significantly below it); Tol.: genres within 2 points of the genre's best single verifier (upper end of the interval); Eff.: genres where it is also no slower; Worse: genres significantly worse than under the global choice; All and ms: BAcc and latency on all targets. Combinations output decisions, so AUROC is not defined.",
  "new": "A held-out genre given the verifier and threshold chosen on the other genres of its RQ3 transfer group, without its own labels (BAcc points). Own: selection with the genre's own labels; Global: the global choice; $\\Delta$: change from the global choice, with its 95\\% interval.",
  "genre": "Combinations on each genre (BAcc, FNR and FPR in points; ms per target). Gap: BAcc minus the single-verifier frontier at the same latency, with its 95\\% interval; Below: BAcc of the genre's best single verifier minus that of the combination (upper end of its interval in brackets); E: efficient on the genre (within 2 points of the best single verifier, at no higher latency).",
  "casc": "The eight cascades with the highest worst-genre BAcc on the training folds (BAcc points, mean over folds). The first verifier decides targets whose score lies far from its threshold and defers the rest to the second; Defer: the share of training targets deferred by design, and the share deferred on test targets; All, Worst and ms: BAcc on all targets, worst-genre BAcc on the test folds and latency.",
 }, "zh": {
  "oracle": "九个本地核验器的互补性（BAcc 百分点，RQ1 判定）。Oracle：只要有一个核验器判断正确就算正确，是上界而不是方法。最优：该集合上最好的单个核验器；差距：Oracle 减最优，附 95\\% 区间；无一正确和全部正确：没有核验器和所有核验器都判断正确的目标句占比（\\%）；Claude：Claude Sonnet 5.5，用于比较。",
  "summ": "九个本地核验器的组合与全局选择的比较（BAcc 百分点；所有选择都在训练折上拟合）。最差：最差体裁的 BAcc 及 95\\% 区间；$\\Delta$：最差体裁 BAcc 相对全局选择的变化及区间；前沿：组合位于单核验器前沿上或之外的体裁数（括号内为显著低于前沿的体裁数）；容差：与该体裁最好的单核验器相差不超过 2 个点的体裁数（按区间上端）；高效：同时不更慢的体裁数；变差：显著差于全局选择的体裁；全部和 ms：全部目标句上的 BAcc 和时延。组合输出的是判定，因此 AUROC 没有定义。",
  "new": "被留出的体裁使用在其 RQ3 迁移组其他体裁上选定的核验器和阈值，不使用自身标注（BAcc 百分点）。自身：用该体裁自身标注选择；全局：全局选择；$\\Delta$：相对全局选择的变化及 95\\% 区间。",
  "genre": "各组合在每个体裁上的结果（BAcc、FNR 和 FPR 为百分点；ms 为每个目标句的时延）。差距：BAcc 减去相同时延下单核验器前沿的值，附 95\\% 区间；低于：该体裁最好的单核验器的 BAcc 减去组合的 BAcc（括号内为区间上端）；E：在该体裁上高效（与最好的单核验器相差不超过 2 个点，且时延不更高）。",
  "casc": "训练折上最差体裁 BAcc 最高的八个级联（BAcc 百分点，折间平均）。第一个核验器判定分数远离其阈值的目标句，其余交给第二个；延后：按设计在训练目标句中延后的比例，以及在测试目标句中实际延后的比例；全部、最差和 ms：全部目标句上的 BAcc、测试折上最差体裁的 BAcc 和时延。",
 }}


def table(colspec, header, rows, cap, label, size="\\footnotesize", sep="4pt", resize=False):
    tab = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header, "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]
    if resize:
        tab = ["\\resizebox{\\linewidth}{!}{%"] + tab + ["}"]
    return "\n".join(["\\begin{table}[H]", "\\centering", size, f"\\setlength{{\\tabcolsep}}{{{sep}}}", *tab,
                      f"\\caption{{{cap}}}", f"\\label{{{label}}}", "\\end{table}", ""])


for lang in ["en", "zh"]:
    gn = dict(zip(G, GT[lang]))
    out = []
    # oracle
    hdr = {"en": "\\textbf{Set} & \\textbf{n} & \\textbf{Oracle} & \\textbf{Best} & & \\textbf{Gap} & \\textbf{None} & \\textbf{All} & \\textbf{Claude} \\\\",
           "zh": "\\textbf{集合} & \\textbf{n} & \\textbf{Oracle} & \\textbf{最优} & & \\textbf{差距} & \\textbf{无一正确} & \\textbf{全部正确} & \\textbf{Claude} \\\\"}[lang]
    rows = []
    for _, r in orc.iterrows():
        kind, _, nm = r.set.partition(":")
        name = SET[lang]["all"] if r.set == "all" else (gn[nm] if kind == "genre" else SET[lang][nm])
        if r.set == "genre:news" or r.set.startswith("stratum:") and r.set == orc.set[orc.set.str.startswith("stratum:")].iloc[0]:
            rows.append("\\addlinespace[2pt]")
        rows.append(f"{name} & {r.n:,} & {f1(r.oracle_bacc)} & {short(r.best_single)} & {f1(r.best_single_bacc)} & {f1(r.gap)} {iv(r.gap_lo, r.gap_hi)} & {f1(r.all_wrong_share)} & {f1(r.all_right_share)} & {f1(r.claude_bacc)} \\\\".replace(",", "{,}", 1) if r.n >= 1000 else
                    f"{name} & {r.n} & {f1(r.oracle_bacc)} & {short(r.best_single)} & {f1(r.best_single_bacc)} & {f1(r.gap)} {iv(r.gap_lo, r.gap_hi)} & {f1(r.all_wrong_share)} & {f1(r.all_right_share)} & {f1(r.claude_bacc)} \\\\")
    out.append("%% BLOCK oracle\n" + table("@{}l r r lr l rr r@{}", hdr, rows, CAP[lang]["oracle"], "tab:oracle", "\\scriptsize", "3.5pt"))
    # summary
    hdr = {"en": "\\textbf{Combination} & \\textbf{Worst} & & $\\boldsymbol{\\Delta}$ & \\textbf{Front.} & \\textbf{Tol.} & \\textbf{Eff.} & \\textbf{Worse} & \\textbf{All} & \\textbf{ms} \\\\",
           "zh": "\\textbf{组合} & \\textbf{最差} & & $\\boldsymbol{\\Delta}$ & \\textbf{前沿} & \\textbf{容差} & \\textbf{高效} & \\textbf{变差} & \\textbf{全部} & \\textbf{ms} \\\\"}[lang]
    rows = []
    for c in COMB:
        r = sm[sm.combo == c].iloc[0]
        z = gr[gr.combo == c]
        nsb = int((z.frontier_gap_hi < 0).sum())
        worse = "" if pd.isna(r.genres_worse_than_global) else ", ".join(gn[x] for x in r.genres_worse_than_global.split())
        d = "--" if c == "Global choice" else f"{sg(r.d_worst_vs_global)} {iv(r.d_worst_lo, r.d_worst_hi)}"
        if r.d_worst_sig and c != "Global choice":
            d = "\\textbf{" + d + "}"
        rows.append(f"{CN[lang][c]} & {f1(r.worst_bacc)} {iv(r.worst_lo, r.worst_hi)} & {gn[r.worst_genre]} & {d} & {r.n_on_frontier} ({nsb}) & {r.n_within_tol} & {r.n_efficient} & {worse} & {f1(r.bacc_all)} & {r.latency_all_ms:.0f} \\\\")
    out.append("%% BLOCK summ\n" + table("@{}l ll l c c c p{3.8cm} r r@{}", hdr, rows, CAP[lang]["summ"], "tab:combos", "\\scriptsize", "3pt", resize=True))
    # new genre
    hdr = {"en": "\\textbf{Held out} & \\textbf{Chosen on} & \\textbf{Verifier} & \\textbf{BAcc} & \\textbf{ms} & \\textbf{Own} & \\textbf{Global} & $\\boldsymbol{\\Delta}$ \\\\",
           "zh": "\\textbf{留出体裁} & \\textbf{选择依据} & \\textbf{核验器} & \\textbf{BAcc} & \\textbf{ms} & \\textbf{自身} & \\textbf{全局} & $\\boldsymbol{\\Delta}$ \\\\"}[lang]
    rows = []
    for _, r in ng.iterrows():
        src = ", ".join(gn[x] for x in r.source_genres.split()) if r.source_genres != "all other genres" else ("all others" if lang == "en" else "其余全部")
        d = f"{sg(r.d_vs_global)} {iv(r.d_lo, r.d_hi)}"
        if r.d_hi < 0 or r.d_lo > 0:
            d = "\\textbf{" + d + "}"
        rows.append(f"{gn[r.genre]} & {src} & {short(r.chosen)} & {f1(r.bacc)} & {r.latency_ms:.0f} & {f1(r.own_labels_bacc)} & {f1(r.global_bacc)} & {d} \\\\")
    out.append("%% BLOCK new\n" + table("@{}l p{3.4cm} l r r r r l@{}", hdr, rows, CAP[lang]["new"], "tab:newgenre", "\\scriptsize", "3.5pt"))
    # per-genre tables (appendix), two halves
    hdr = {"en": "\\textbf{Combination} & \\textbf{Genre} & \\textbf{BAcc} & \\textbf{FNR} & \\textbf{FPR} & \\textbf{ms} & \\textbf{Gap} & \\textbf{Below} & \\textbf{E} \\\\",
           "zh": "\\textbf{组合} & \\textbf{体裁} & \\textbf{BAcc} & \\textbf{FNR} & \\textbf{FPR} & \\textbf{ms} & \\textbf{差距} & \\textbf{低于} & \\textbf{E} \\\\"}[lang]
    for part, cs in [(1, COMB[:5]), (2, COMB[5:])]:
        rows = []
        for c in cs:
            for i, g in enumerate(G):
                r = gr[(gr.combo == c) & (gr.genre == g)].iloc[0]
                rows.append(f"{CN[lang][c] if i == 0 else ''} & {gn[g]} & {f1(r.bacc)} {iv(r.bacc_lo, r.bacc_hi)} & {f1(r.fnr)} & {f1(r.fpr)} & {r.latency_ms:.0f} & {neg(f1(r.frontier_gap))} {iv(r.frontier_gap_lo, r.frontier_gap_hi)} & {neg(f1(r.below_best))} ({neg(f1(r.below_best_hi))}) & {'E' if r.efficient else ''} \\\\")
            rows.append("\\addlinespace[2pt]")
        rows.pop()
        out.append(f"%% BLOCK genre{part}\n" + table("@{}ll l rr r l l c@{}", hdr, rows, CAP[lang]["genre"], f"tab:combos-genre{part}", "\\scriptsize", "3pt"))
    # cascades (appendix)
    hdr = {"en": "\\textbf{First} & \\textbf{Second} & \\textbf{Defer} & & \\textbf{All} & \\textbf{Worst} & & \\textbf{ms} \\\\",
           "zh": "\\textbf{第一个} & \\textbf{第二个} & \\textbf{延后} & & \\textbf{全部} & \\textbf{最差} & & \\textbf{ms} \\\\"}[lang]
    rows = []
    for _, r in ca.sort_values("train_worst_bacc", ascending=False).head(8).iterrows():
        wg = min(G, key=lambda g: r[f"bacc:{g}"])
        rows.append(f"{short(r.fast)} & {short(r.strong)} & {r.defer:.1f} & {r.deferred_share:.2f} & {f1(r.bacc)} & {f1(r[f'bacc:{wg}'])} & {gn[wg]} & {r.latency_ms:.0f} \\\\")
    out.append("%% BLOCK casc\n" + table("@{}ll rr r rl r@{}", hdr, rows, CAP[lang]["casc"], "tab:cascades", "\\scriptsize", "4pt"))
    Path(f"{TEX}_{lang}.tex").write_text("\n".join(out))
print("ok")

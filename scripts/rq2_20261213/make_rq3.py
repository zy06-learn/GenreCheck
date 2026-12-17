"""RQ3 figure and tables. Usage: RQ3_DIR RQ1_DIR FIG_DIR TEX_PREFIX"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R3, R1, FIG, TEX = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
G = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GH = {"en": ["News", "Papers", "Reports", "Web", "Meet.", "Interv.", "Dial.", "Narr."],
      "zh": ["新闻", "论文", "报告", "网页", "会议", "访谈", "对话", "叙事"]}
tp = pd.read_csv(R3 / "transfer_pairs.csv")
fr = pd.read_csv(R1 / "frontier_natural.csv")
fr = fr[fr.metric == "bacc"]
LATG = {(r.verifier, r.setting): r.latency_ms for _, r in fr.iterrows()}
f1 = lambda x: f"{x:.1f}".replace("-0.0", "0.0")
neg = lambda s: s.replace("-", "$-$")

# ------------------------------------------------------------------ figure: matrices
fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.3))
for ax, key, title, cmap, vmax in [(axs[0], "loss_bacc_main", "Selection loss (BAcc points)", "Greys", 10),
                                   (axs[1], "tau_bacc", "Ranking agreement (Kendall $\\tau$)", "Greys_r", 1)]:
    M = np.full((8, 8), np.nan)
    for _, r in tp.iterrows():
        M[G.index(r.A), G.index(r.B)] = r[key]
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax)
    for _, r in tp.iterrows():
        i, j = G.index(r.A), G.index(r.B)
        v = r[key]
        txt = f"{v:.1f}" if key.startswith("loss") else f"{v:.2f}"
        dark = (v > vmax * 0.55) if key.startswith("loss") else (v < 0.45)
        ax.text(j, i - 0.12, txt, ha="center", va="center", fontsize=6, color="white" if dark else "black")
        mark = ("T" if r.transfers else "") + ("" if r.controlled else "*")
        if mark:
            ax.text(j, i + 0.25, mark, ha="center", va="center", fontsize=5.5, color="white" if dark else "black",
                    fontweight="bold")
    ax.set_xticks(range(8)); ax.set_xticklabels(GH["en"], rotation=45, ha="right")
    ax.set_yticks(range(8)); ax.set_yticklabels(GH["en"])
    ax.set_xlabel("to genre B"); ax.set_ylabel("from genre A"); ax.set_title(title, pad=3)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
fig.tight_layout(w_pad=1.0)
fig.savefig(FIG / "rq3_transfer_matrix.pdf"); plt.close(fig)

CAP = {"en": {
  "pairs": "Transfer from genre A to genre B for every ordered pair (BAcc points; within the length bins both genres fill, except pairs marked *, which share no bin and use all targets). Loss: selection loss among the ten main verifiers, with its 95\\% interval in brackets; Local: the same among the nine local verifiers; A-best and B-best: the verifier best on A and on B; ms: latency on B of the verifier chosen on A (-- for Claude Sonnet 5.5, whose latency is not measured locally); $\\tau$: Kendall $\\tau$ between the orders of the 18 local configurations on A and on B, by BAcc; Thr.: threshold loss of the verifier chosen on A. T: efficiency transfers (upper end of the loss interval below 2 points and $\\tau$ significantly positive).",
  "summ": "Each genre as source and as target of transfer: the number of genres it transfers to (as A) and that transfer to it (as B), with the mean selection loss out and in, ranking agreement and threshold loss in (averaged over the 18 local configurations) over its seven pairs (BAcc points).",
  "mantel": "What decides transfer: Mantel correlation between the symmetrized transfer matrices and four distances between genres, with exact permutation $p$-values over all relabelings of the eight genres; partial tests control the length and task distances. Selection loss and $1-\\tau$ are distances, so a positive $r$ means that more distant genres transfer worse.",
  "match": "Profile matching: selection loss from A to B (BAcc points) when A is reweighted to B's length distribution only (Length) and to B's length and dimension distribution (Matched), with the change and its 95\\% interval; ESS: effective number of A targets after matching. Bold: interval excludes zero.",
 }, "zh": {
  "pairs": "每个有序体裁对从体裁 A 到体裁 B 的迁移（BAcc 百分点；在两个体裁共有的长度区间内计算，标 * 的体裁对没有共有区间，使用全部目标句）。损失：在十个主要核验器中的选择损失，方括号内为 95\\% 区间；本地：在九个本地核验器中的同一量；A 最优和 B 最优：在 A 和 B 上最好的核验器；ms：在 A 上选出的核验器在 B 上的时延（Claude Sonnet 5.5 的时延未在本地测量，记为 --）；$\\tau$：18 个本地配置在 A 与 B 上按 BAcc 排序的 Kendall $\\tau$；阈值：在 A 上选出的核验器的阈值损失。T：效率可以迁移（损失区间上端低于 2 个百分点，且 $\\tau$ 显著为正）。",
  "summ": "各体裁作为迁移的来源和目标：它能迁移到的体裁数（作为 A）和能迁移到它的体裁数（作为 B），以及它所在七个体裁对上的平均迁出与迁入选择损失、排序一致性和迁入阈值损失（对 18 个本地配置平均）（BAcc 百分点）。",
  "mantel": "决定迁移的因素：对称化的迁移矩阵与体裁之间四种距离的 Mantel 相关，$p$ 值来自对八个体裁全部重新标记的精确置换检验；偏 Mantel 检验控制长度和任务距离。选择损失和 $1-\\tau$ 都是距离，因此 $r$ 为正表示距离越远的体裁迁移越差。",
  "match": "画像匹配：把 A 只按 B 的长度分布重新加权（长度）和按 B 的长度与维度分布重新加权（匹配）时，从 A 到 B 的选择损失（BAcc 百分点），以及变化量和 95\\% 区间；ESS：匹配后 A 的有效目标句数。加粗：区间不含零。",
 }}


def table(colspec, header, rows, cap, label, size="\\scriptsize", sep="3pt"):
    return "\n".join(["\\begin{table}[H]", "\\centering", size, f"\\setlength{{\\tabcolsep}}{{{sep}}}",
                      f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header, "\\midrule", *rows, "\\bottomrule",
                      "\\end{tabular}", f"\\caption{{{cap}}}", f"\\label{{{label}}}", "\\end{table}", ""])


mt = pd.read_csv(R3 / "mantel.csv")
ma = pd.read_csv(R3 / "matching.csv")
short = lambda v: v.replace("Bespoke-MiniCheck-7B", "Bespoke-7B").replace("Claude Sonnet 5.5", "Claude").replace("AlignScore-large", "AlignScore-l")
for lang in ["en", "zh"]:
    out = []
    gn = dict(zip(G, GH[lang]))
    # full pair tables (two halves)
    for part, As in [(1, G[:4]), (2, G[4:])]:
        hdr = {"en": "\\textbf{A} & \\textbf{B} & \\textbf{Loss} & \\textbf{Local} & \\textbf{A-best} & \\textbf{B-best} & \\textbf{ms} & $\\boldsymbol{\\tau}$ & \\textbf{Thr.} & \\textbf{T} \\\\",
               "zh": "\\textbf{A} & \\textbf{B} & \\textbf{损失} & \\textbf{本地} & \\textbf{A 最优} & \\textbf{B 最优} & \\textbf{ms} & $\\boldsymbol{\\tau}$ & \\textbf{阈值} & \\textbf{T} \\\\"}[lang]
        rows = []
        for A in As:
            for i, (_, r) in enumerate(tp[tp.A == A].iterrows()):
                lat = LATG.get((r.best_A_bacc_main, r.B))
                rows.append(" & ".join([gn[A] if i == 0 else "", gn[r.B] + ("" if r.controlled else "*"),
                                        f"{f1(r.loss_bacc_main)} [{f1(r.loss_bacc_main_lo)}, {f1(r.loss_bacc_main_hi)}]",
                                        f1(r.loss_bacc_local), short(r.best_A_bacc_main), short(r.best_B_bacc_main),
                                        "--" if lat is None or pd.isna(lat) else f"{lat:.0f}",
                                        f"{r.tau_bacc:.2f}", neg(f1(r.thr_loss_selected)), "T" if r.transfers else ""]) + " \\\\")
            rows.append("\\addlinespace[2pt]")
        rows.pop()
        out.append(f"%% BLOCK pairs{part}\n" + table("@{}ll l r ll r r r c@{}", hdr, rows, CAP[lang]["pairs"], f"tab:pairs{part}", "\\scriptsize", "3pt"))
    # per-genre summary
    hdr = {"en": "\\textbf{Genre} & \\textbf{To} & \\textbf{From} & \\textbf{Loss out} & \\textbf{Loss in} & $\\boldsymbol{\\tau}$ & \\textbf{Thr. in} \\\\",
           "zh": "\\textbf{体裁} & \\textbf{迁出} & \\textbf{迁入} & \\textbf{迁出损失} & \\textbf{迁入损失} & $\\boldsymbol{\\tau}$ & \\textbf{迁入阈值损失} \\\\"}[lang]
    rows = []
    for g in G:
        o, i_ = tp[tp.A == g], tp[tp.B == g]
        tau = pd.concat([o.tau_bacc, i_.tau_bacc]).mean()
        rows.append(f"{gn[g]} & {int(o.transfers.sum())} & {int(i_.transfers.sum())} & {f1(o.loss_bacc_main.mean())} & {f1(i_.loss_bacc_main.mean())} & {tau:.2f} & {neg(f1(i_.thr_loss_mean.mean()))} \\\\")
    out.append("%% BLOCK summ\n" + table("@{}l rr rr r r@{}", hdr, rows, CAP[lang]["summ"], "tab:transfer-summary", "\\footnotesize", "4pt"))
    # mantel
    DN = {"en": {"family": "Surface family", "profile": "Information profile", "length": "Source length", "task": "Task"},
          "zh": {"family": "表层类别", "profile": "信息画像", "length": "来源长度", "task": "任务"}}[lang]
    TN = {"selection loss": "Selection loss" if lang == "en" else "选择损失", "1 - tau": "$1-\\tau$"}
    hdr = ("\\textbf{Distance} & \\textbf{Control} & " if lang == "en" else "\\textbf{距离} & \\textbf{控制} & ") + \
        " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{TN[t]}}}}}" for t in TN) + " \\\\\n\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}\n & & $r$ & $p$ & $r$ & $p$ \\\\"
    rows = []
    for (dn, ctl), z in mt.groupby(["distance", "control"], sort=False, dropna=False):
        z = z.set_index("target")
        ctl = "" if pd.isna(ctl) else ctl
        ctl_t = ("length, task" if lang == "en" else "长度、任务") if ctl else "--"
        rows.append(f"{DN[dn]} & {ctl_t} & " + " & ".join(f"{neg(f'{z.loc[t, chr(114)]:.2f}')} & {z.loc[t, 'p']:.3f}" for t in TN) + " \\\\")
    out.append("%% BLOCK mantel\n" + table("@{}ll rr rr@{}", hdr, rows, CAP[lang]["mantel"], "tab:mantel", "\\footnotesize", "5pt"))
    # matching (appendix)
    hdr = {"en": "\\textbf{A} & \\textbf{B} & \\textbf{Length} & \\textbf{Matched} & \\textbf{Change} & \\textbf{95\\% CI} & \\textbf{ESS} \\\\",
           "zh": "\\textbf{A} & \\textbf{B} & \\textbf{长度} & \\textbf{匹配} & \\textbf{变化} & \\textbf{95\\% 区间} & \\textbf{ESS} \\\\"}[lang]
    rows = []
    for _, r in ma.iterrows():
        b = r.bacc_d_sig
        ch = neg(f"{r.bacc_d:+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0"))
        chb = ("\\textbf{" + ch + "}") if b else ch
        rows.append(f"{gn[r.A]} & {gn[r.B]} & {f1(r.bacc_length)} & {f1(r.bacc_matched)} & {chb} & [{neg(f1(r.bacc_d_lo))}, {neg(f1(r.bacc_d_hi))}] & {r.ess:.0f} \\\\")
    out.append("%% BLOCK match\n" + table("@{}ll rr r r r@{}", hdr, rows, CAP[lang]["match"], "tab:matching", "\\scriptsize", "4pt"))
    Path(f"{TEX}_{lang}.tex").write_text("\n".join(out))
print("ok")

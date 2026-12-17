"""RQ2 figures and LaTeX tables (EN and ZH captions). Usage: NAT_DIR CTRL_DIR FIG_DIR TEX_OUT_PREFIX
Writes FIG_DIR/rq2_effects_auroc.pdf, FIG_DIR/rq2_e1.pdf and TEX_OUT_PREFIX_{en,zh}.tex with blocks '%% BLOCK name'."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

NAT, CTL, FIG, TEX = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42})
V = ["SummaC-Conv", "InFusE", "AlignScore-large", "Bespoke-MiniCheck-7B", "FactCG", "FactCC, chunked",
     "HHEM-2.1-Open", "Qwen3.5-9B", "Claude Sonnet 5.5", "ROUGE-L"]
MK = dict(zip(V, ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<"]))
COL = dict(zip(V, plt.get_cmap("tab10").colors))
V9 = [v for v in V if v != "Claude Sonnet 5.5"]
G = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GH = ["News", "Papers", "Reports", "Web", "Meet.", "Interv.", "Dial.", "Narr."]
DIMS = ["L1", "L2", "I1", "I2t", "I2s", "I3"]
LEV = {"L1": ["high", "mid", "low"], "L2": ["zero", "low", "high"], "I1": ["high", "mid", "low"],
       "I2t": ["no", "yes"], "I2s": ["none", "some", "all"], "I3": ["none", "copied", "derived"]}
DT = {"L1": "L1 density", "L2": "L2 span", "I1": "I1 coverage", "I2t": "I2 target", "I2s": "I2 source", "I3": "I3 numbers"}
f1 = lambda x: f"{x:.1f}".replace("-0.0", "0.0")
sg = lambda x: f"{x:+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0").replace("-", "$-$").replace("+", "$+$")
bold = lambda s, b: f"\\textbf{{{s}}}" if b else s
ARR = lambda d, s: ("$^{\\uparrow}$" if d > 0 else "$^{\\downarrow}$") if s else "\\phantom{$^{\\uparrow}$}"

# ------------------------------------------------------------------ figure: effects (AUROC per stratum)
ef = pd.read_csv(NAT / "effects.csv")
fig, axs = plt.subplots(2, 3, figsize=(6.8, 4.6), sharey=True)
for ax, D in zip(axs.flat, DIMS):
    x = ef[ef.dim == D]
    for v in V:
        z = x[x.verifier == v].set_index("stratum").loc[LEV[D]]
        ax.plot(range(len(LEV[D])), z.auroc, marker=MK[v], color=COL[v], lw=0.8, markersize=3.6)
    ax.set_xticks(range(len(LEV[D]))); ax.set_xticklabels(LEV[D]); ax.set_xlim(-0.3, len(LEV[D]) - 0.7)
    ax.set_title(DT[D] + " (easy $\\rightarrow$ hard)", pad=2); ax.grid(alpha=0.2, lw=0.4)
for ax in axs[:, 0]:
    ax.set_ylabel("AUROC (equal length)")
h = [Line2D([], [], marker=MK[v], ls="-", lw=0.8, color=COL[v], markersize=4, label=v.replace(", chunked", "")) for v in V]
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.3, h_pad=1.0)
fig.savefig(FIG / "rq2_effects_auroc.pdf"); plt.close(fig)

# ------------------------------------------------------------------ figure: E1
va = pd.read_csv(CTL / "values.csv")
e1 = va[(va.E == "E1") & (va.genre == "all")]
CON = ["orig-start", "1024-start", "2048-start", "4096-start", "8192-start"]
XL = ["original", "1K", "2K", "4K", "8K"]
fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.5))
for v in V9:
    z = e1[e1.verifier == v].set_index("cond").loc[CON]
    for ax, k in zip(axs, ["auroc", "bacc", "lat"]):
        ax.plot(range(5), z[k], marker=MK[v], color=COL[v], lw=0.8, markersize=3.6)
for ax, t in zip(axs, ["AUROC", "BAcc", "ms per target (log scale)"]):
    ax.set_xticks(range(5)); ax.set_xticklabels(XL); ax.set_title(t, pad=2); ax.grid(alpha=0.2, lw=0.4)
    ax.set_xlabel("source padded to")
axs[2].set_yscale("log")
h = [Line2D([], [], marker=MK[v], ls="-", lw=0.8, color=COL[v], markersize=4, label=v.replace(", chunked", "")) for v in V9]
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=0.6)
fig.savefig(FIG / "rq2_e1.pdf"); plt.close(fig)

# ------------------------------------------------------------------ tables
CAP = {
 "en": {
  "prof": "Information profile of each genre on the common set, at the genre's own source lengths ($\\times 100$): L1, share of the source tokens that hold the needed information; L2 multi, share of targets whose information lies in more than one place; L2, mean span as a share of the source; I1, share of target words inside fragments shared with the source set; I2 target, share of targets that need the surrounding text; I2 source, mean share of source-set units that need context; I3 numbers, share of targets with numbers; I3 derived, share with a figure not found in the source set. $^{\\uparrow}$/$^{\\downarrow}$: significantly higher/lower than on the mixed benchmark with the genre's length distribution (Appendix Table~\\ref{tab:prof-mixed}).",
  "profmix": "Information profile of the mixed benchmark with each genre's length distribution ($\\times 100$), the reference of Table~\\ref{tab:prof}.",
  "eff": "Dimension effects at equal source length: value on the hardest stratum minus value on the easiest stratum, in AUROC and BAcc ($\\times 100$). Strata: L1 lowest vs.\\ highest density tertile; L2 span above the median vs.\\ one place; I1 lowest vs.\\ highest coverage tertile; I2 target needs context vs.\\ not; I2 source all units vs.\\ no unit need context; I3 derived vs.\\ copied figures. Bold: 95\\% bootstrap interval excludes zero. Per-stratum values with latency: Appendix~\\ref{app:rq2}.",
  "effr": "Dimension effects on the direction of errors at equal source length: hardest minus easiest stratum in FNR and FPR (points). Strata and bold as in Table~\\ref{tab:eff}.",
  "effraw": "Values per stratum of {d} at equal source length ($\\times 100$; latency in ms per target, the same for all strata because it is measured per genre and length bin).",
  "dec": "Decomposition of the significant BAcc gaps at equal length (genre minus mixed benchmark with the genre's length distribution, common set, points). Composition: part due to how often each stratum occurs in the genre, by dimension; coefficients: part due to how much the same stratum lowers or raises correctness in the genre; remainder: not explained by the dimensions. Parts add up to the gap. Bold: 95\\% bootstrap interval excludes zero. All 80 verifier--genre pairs: Appendix Tables~\\ref{tab:dec-all1} and~\\ref{tab:dec-all2}.",
  "decall": "Decomposition of the BAcc gap at equal length for every verifier--genre pair ({gs}); columns as in Table~\\ref{tab:dec}.",
  "e1": "E1, padding: change against the unpadded item when the source is padded with unrelated text of the same genre to 1K--8K tokens (AUROC, BAcc, FNR and FPR in points, paired items; the original stays at the start). Latency: ms per target unpadded and at 8K. Bold: 95\\% interval from resampling base sources excludes zero. HHEM-2.1-Open fails on 59 items at 8K (memory limit); they are left out of its comparison.",
  "e1pos": "E1, position at 4K: change when the original source is placed in the middle or at the end of the padding instead of at the start ($\\times 100$, paired items). Bold as in Table~\\ref{tab:e1}.",
  "e2": "E2, moving: change against the rewritten source in its original order (baseline) when the places holding the needed information are gathered (span 0) or spread over the source, and spread against the control in which as many other sentences are moved as far (points, paired items). Rewrite: the baseline against the unedited source. Latency: ms per target at the baseline. Bold: 95\\% interval from resampling base sources excludes zero.",
  "eraw": "Values per condition in the controlled experiments ($\\times 100$; latency in ms per target), on all items scored in the condition.",
 },
 "zh": {
  "prof": "共同集合上各体裁的信息画像，按该体裁自身的来源长度计算（$\\times 100$）：L1，所需信息占来源 token 的比例；L2 多处，所需信息分布在多于一处的目标句比例；L2，跨度占来源的平均比例；I1，目标句的词落在与来源集合共享片段内的比例；I2 目标，需要上下文才能理解的目标句比例；I2 源，来源集合单元中需要上下文的平均比例；I3 数字，含数字的目标句比例；I3 推导，含来源集合中找不到的数字的目标句比例。$^{\\uparrow}$/$^{\\downarrow}$：显著高于/低于具有该体裁长度分布的混合基准（附录表~\\ref{tab:prof-mixed}）。",
  "profmix": "具有各体裁长度分布的混合基准的信息画像（$\\times 100$），即表~\\ref{tab:prof} 的参照。",
  "eff": "相同来源长度下的维度效应：最难分层减最易分层，单位为 AUROC 和 BAcc（$\\times 100$）。分层：L1 密度最低三分位对最高三分位；L2 跨度高于中位数对只有一处；I1 覆盖最低三分位对最高三分位；I2 目标需要上下文对不需要；I2 源全部单元需要上下文对没有单元需要；I3 推导数字对照抄数字。加粗：95\\% bootstrap 区间不含零。各分层的取值与时延见附录~\\ref{app:rq2}。",
  "effr": "相同来源长度下维度对错误方向的效应：最难减最易分层的 FNR 与 FPR（百分点）。分层与加粗同表~\\ref{tab:eff}。",
  "effraw": "相同来源长度下 {d} 各分层的取值（$\\times 100$；时延为每个目标句的毫秒数，按体裁与长度区间测量，因此各分层相同）。",
  "dec": "相同长度下显著 BAcc 差距的分解（体裁减去具有该体裁长度分布的混合基准，共同集合，百分点）。组成：各分层在该体裁中出现频率不同带来的部分，按维度列出；系数：同一分层在该体裁中对正确率影响不同带来的部分；剩余：维度无法解释的部分。各部分之和等于差距。加粗：95\\% bootstrap 区间不含零。全部 80 个核验器--体裁组合见附录表~\\ref{tab:dec-all1} 与~\\ref{tab:dec-all2}。",
  "decall": "每个核验器--体裁组合在相同长度下 BAcc 差距的分解（{gs}）；各列同表~\\ref{tab:dec}。",
  "e1": "E1 填充：来源用同体裁的无关文本填充到 1K--8K token 后，相对未填充条目的变化（AUROC、BAcc、FNR 与 FPR，百分点，配对条目；原文保持在开头）。时延：未填充与 8K 时每个目标句的毫秒数。加粗：对基础条目的来源重抽样得到的 95\\% 区间不含零。HHEM-2.1-Open 在 8K 时有 59 个条目因显存上限失败，其比较不含这些条目。",
  "e1pos": "E1 4K 时的位置：原文放在填充文本中间或末尾而非开头时的变化（$\\times 100$，配对条目）。加粗同表~\\ref{tab:e1}。",
  "e2": "E2 移动：相对按原顺序排列的改写来源（基线），把所需信息所在之处聚拢（跨度为 0）或分散到全文时的变化，以及分散相对对照（移动同样多的其他句子、同样的距离）的变化（百分点，配对条目）。改写：基线相对未编辑来源。时延：基线时每个目标句的毫秒数。加粗：对基础条目的来源重抽样得到的 95\\% 区间不含零。",
  "eraw": "控制实验各条件下的取值（$\\times 100$；时延为每个目标句的毫秒数），基于该条件下所有得到分数的条目。",
 }}
DN = {"en": {"L1": "L1 (evidence density)", "L2": "L2 (evidence span)", "I1": "I1 (lexical coverage)",
             "I2t": "I2, target side", "I2s": "I2, source side", "I3": "I3 (numbers)"},
      "zh": {"L1": "L1（证据密度）", "L2": "L2（证据跨度）", "I1": "I1（词汇覆盖）", "I2t": "I2 目标侧",
             "I2s": "I2 源侧", "I3": "I3（数字）"}}
VH = {"en": "Verifier", "zh": "核验器"}

pr = pd.read_csv(NAT / "profiles.csv")
PROW = [("L1 density", "L1"), ("L2 multi-place share", "L2 multi"), ("L2 span", "L2"), ("I1 coverage", "I1"),
        ("I2 target needs context", "I2 target"), ("I2 source share", "I2 source"), ("I3 has numbers", "I3 numbers"),
        ("I3 derived", "I3 derived")]
ct = pd.read_csv(NAT / "effects_contrast.csv")
dec = pd.read_csv(NAT / "decomposition.csv")
dec = dec[dec.metric == "bacc"]
ctr = pd.read_csv(CTL / "contrasts.csv")
ctr = ctr[ctr.genre == "all"]
fails = pd.read_csv(CTL / "failures.csv")
LAB_PROF = {"en": "Dimension", "zh": "维度"}


def table(lang, key, colspec, header, rows, label, size="\\footnotesize", sep="3.2pt", fmtcap=None, resize=False):
    cap = CAP[lang][key] if fmtcap is None else CAP[lang][key].replace("{d}", fmtcap.get("d", "")).replace("{gs}", fmtcap.get("gs", ""))
    return "\n".join(["\\begin{table}[H]", "\\centering", size, f"\\setlength{{\\tabcolsep}}{{{sep}}}",
                      ("\\resizebox{\\linewidth}{!}{" if resize else "") + f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header, "\\midrule", *rows, "\\bottomrule",
                      "\\end{tabular}" + ("}" if resize else ""), f"\\caption{{{cap}}}", f"\\label{{{label}}}", "\\end{table}", ""])


GHZ = ["新闻", "论文", "报告", "网页", "会议", "访谈", "对话", "叙事"]
PLZ = {"L2 multi": "L2 多处", "I2 target": "I2 目标", "I2 source": "I2 源", "I3 numbers": "I3 数字", "I3 derived": "I3 推导"}
for lang in ["en", "zh"]:
    out = []
    GHL = GH if lang == "en" else GHZ
    gh = " & ".join(f"\\textbf{{{x}}}" for x in GHL)
    # profiles
    rows, rows_m = [], []
    for dim, lab in PROW:
        z = pr[pr.dim == dim].set_index("genre")
        lab = lab if lang == "en" else PLZ.get(lab, lab)
        rows.append(lab + " & " + " & ".join(f1(100 * z.loc[g, "genre_value"]) + ARR(z.loc[g, "d"], z.loc[g, "d_sig"]) for g in G) + " \\\\")
        rows_m.append(lab + " & " + " & ".join(f1(100 * z.loc[g, "mixed_value"]) for g in G) + " \\\\")
    out.append("%% BLOCK prof\n" + table(lang, "prof", "@{}l rrrrrrrr@{}", f"\\textbf{{{LAB_PROF[lang]}}} & {gh} \\\\", rows, "tab:prof"))
    out.append("%% BLOCK profmix\n" + table(lang, "profmix", "@{}l rrrrrrrr@{}", f"\\textbf{{{LAB_PROF[lang]}}} & {gh} \\\\", rows_m, "tab:prof-mixed"))
    # effects AUROC/BAcc and FNR/FPR
    for key, mets, lab in [("eff", [("auroc", 1), ("bacc", 1)], "tab:eff"), ("effr", [("tpr", -1), ("tnr", -1)], "tab:eff-rates")]:
        h1 = f"\\textbf{{{VH[lang]}}} & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{D.replace('I2t', 'I2 tgt').replace('I2s', 'I2 src')}}}}}" for D in DIMS) + " \\\\"
        cm = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(6))
        sub = " & " + " & ".join(("AUROC & BAcc" if key == "eff" else "FNR & FPR") for _ in DIMS) + " \\\\"
        rows = []
        for v in V:
            cells = []
            for D in DIMS:
                for m, sgn in mets:
                    z = ct[(ct.verifier == v) & (ct.dim == D) & (ct.metric == m)].iloc[0]
                    cells.append(bold(sg(sgn * z.d), z.d_sig))
            rows.append(v + " & " + " & ".join(cells) + " \\\\")
        out.append(f"%% BLOCK {key}\n" + table(lang, key, "@{}l " + "rr" * 6 + "@{}", h1 + "\n" + cm + "\n" + sub, rows, lab, "\\scriptsize", "2.6pt"))
    # per-stratum raw tables
    for D in DIMS:
        lv = LEV[D]
        h1 = f"\\textbf{{{VH[lang]}}} & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{\\textbf{{{x}}}}}" for x in lv) + " & \\textbf{ms} \\\\"
        cm = " ".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(lv)))
        sub = " & " + " & ".join("AUROC & BAcc & FNR & FPR" for _ in lv) + " & \\\\"
        rows = []
        for v in V:
            x = ef[(ef.dim == D) & (ef.verifier == v)].set_index("stratum")
            cells = [f1(x.loc[s, k]) for s in lv for k in ["auroc", "bacc", "fnr", "fpr"]]
            lat = x.latency_ms.iloc[0]
            rows.append(v + " & " + " & ".join(cells) + " & " + ("--" if pd.isna(lat) else f"{lat:.0f}") + " \\\\")
        n = ef[(ef.dim == D) & (ef.verifier == V[0])].set_index("stratum").n
        rows.append("\\midrule\n" + ("Targets" if lang == "en" else "目标句数") + " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{int(n[s]):,}}}".replace(",", "{,}") for s in lv) + " & \\\\")
        out.append(f"%% BLOCK raw{D}\n" + table(lang, "effraw", "@{}l " + "rrrr" * len(lv) + " r@{}", h1 + "\n" + cm + "\n" + sub, rows,
                                                f"tab:eff-raw-{D}", "\\scriptsize", "2.2pt", {"d": DN[lang][D]}))
    # decomposition
    cols = ["gap", "comp:total", "comp:L1", "comp:L2", "comp:I1", "comp:I2t", "comp:I2s", "comp:I3", "coef:total", "remainder"]
    hd = {"en": ["Gap", "Total", "L1", "L2", "I1", "I2t", "I2s", "I3", "Coef.", "Rem."],
          "zh": ["差距", "合计", "L1", "L2", "I1", "I2t", "I2s", "I3", "系数", "剩余"]}[lang]
    h1 = (f"\\textbf{{{('Genre' if lang == 'en' else '体裁')}}} & \\textbf{{{VH[lang]}}} & \\textbf{{{hd[0]}}} & "
          f"\\multicolumn{{7}}{{c}}{{\\textbf{{{('Composition' if lang == 'en' else '组成')}}}}} & \\textbf{{{hd[8]}}} & \\textbf{{{hd[9]}}} \\\\")
    cm = "\\cmidrule(lr){4-10}"
    sub = " & & & " + " & ".join(hd[1:8]) + " & & \\\\"

    def drow(g, v):
        z = dec[(dec.genre == g) & (dec.verifier == v)].set_index("part")
        return " & ".join(bold(sg(z.loc[c, "value"]), z.loc[c, "sig"]) for c in cols)
    rows = []
    for g, gh_ in zip(["papers", "web", "dialogue", "narrative", "interviews", "meetings", "reports", "news"], (["Papers", "Web", "Dial.", "Narr.", "Interv.", "Meet.", "Reports", "News"] if lang == "en" else ["论文", "网页", "对话", "叙事", "访谈", "会议", "报告", "新闻"])):
        sel = [v for v in V if dec[(dec.genre == g) & (dec.verifier == v) & (dec.part == "gap")].sig.iloc[0]]
        for i, v in enumerate(sel):
            rows.append((gh_ if i == 0 else "") + " & " + v + " & " + drow(g, v) + " \\\\")
        if sel and g != "news":
            rows.append("\\addlinespace[2pt]")
    while rows and rows[-1].startswith("\\addlinespace"):
        rows.pop()
    out.append("%% BLOCK dec\n" + table(lang, "dec", "@{}ll rrrrrrrrrr@{}", h1 + "\n" + cm + "\n" + sub, rows, "tab:dec", "\\scriptsize", "2.4pt"))
    for part, gs, lab in [(1, G[:4], "tab:dec-all1"), (2, G[4:], "tab:dec-all2")]:
        rows = []
        for g in gs:
            for i, v in enumerate(V):
                rows.append((GHL[G.index(g)] if i == 0 else "") + " & " + v + " & " + drow(g, v) + " \\\\")
            rows.append("\\addlinespace[2pt]")
        rows.pop()
        out.append(f"%% BLOCK decall{part}\n" + table(lang, "decall", "@{}ll rrrrrrrrrr@{}", h1 + "\n" + cm + "\n" + sub, rows, lab,
                                                      "\\scriptsize", "2.4pt", {"gs": ("、" if lang == "zh" else ", ").join(GHL[G.index(g)] for g in gs)}))
    # E1
    def cv(E, a, b, v, k, sgn=1):
        z = ctr[(ctr.E == E) & (ctr.a == a) & (ctr.b == b) & (ctr.verifier == v)].iloc[0]
        return bold(sg(sgn * z[f"{k}_d"]), z[f"{k}_sig"])
    h1 = (f"\\textbf{{{VH[lang]}}} & \\multicolumn{{4}}{{c}}{{\\textbf{{AUROC}}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{BAcc}}}} & "
          "\\multicolumn{2}{c}{\\textbf{8K}} & \\multicolumn{2}{c}{\\textbf{ms}} \\\\")
    cm = "\\cmidrule(lr){2-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}"
    sub = " & 1K & 2K & 4K & 8K & 4K & 8K & FNR & FPR & " + ("orig." if lang == "en" else "原文") + " & 8K \\\\"
    rows = []
    e1v = va[(va.E == "E1") & (va.genre == "all")]
    for v in V9:
        cells = [cv("E1", f"{L}-start", "orig-start", v, "auroc") for L in [1024, 2048, 4096, 8192]]
        cells += [cv("E1", f"{L}-start", "orig-start", v, "bacc") for L in [4096, 8192]]
        cells += [cv("E1", "8192-start", "orig-start", v, k) for k in ["fnr", "fpr"]]
        z = e1v[e1v.verifier == v].set_index("cond")
        cells += [f"{z.loc['orig-start', 'lat']:.0f}", f"{z.loc['8192-start', 'lat']:.0f}"]
        rows.append(v + " & " + " & ".join(cells) + " \\\\")
    out.append("%% BLOCK e1\n" + table(lang, "e1", "@{}l rrrr rr rr rr@{}", h1 + "\n" + cm + "\n" + sub, rows, "tab:e1", "\\scriptsize", "3pt"))
    h1 = (f"\\textbf{{{VH[lang]}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{('Middle' if lang == 'en' else '中间')}}}}} & "
          f"\\multicolumn{{2}}{{c}}{{\\textbf{{{('End' if lang == 'en' else '末尾')}}}}} \\\\")
    cm = "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}"
    sub = " & AUROC & BAcc & AUROC & BAcc \\\\"
    rows = [v + " & " + " & ".join(cv("E1", f"4096-{p}", "4096-start", v, k) for p in ["middle", "end"] for k in ["auroc", "bacc"]) + " \\\\" for v in V9]
    out.append("%% BLOCK e1pos\n" + table(lang, "e1pos", "@{}l rr rr@{}", h1 + "\n" + cm + "\n" + sub, rows, "tab:e1-pos", "\\scriptsize", "4pt"))
    # E2
    T = {"en": ["Rewrite", "Gathered", "Spread", "Spread vs.\\ control"], "zh": ["改写", "聚拢", "分散", "分散对对照"]}[lang]
    h1 = (f"\\textbf{{{VH[lang]}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{T[0]}}}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{T[1]}}}}} & "
          f"\\multicolumn{{3}}{{c}}{{\\textbf{{{T[2]}}}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{T[3]}}}}} & \\textbf{{ms}} \\\\")
    cm = "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-8} \\cmidrule(lr){9-10}"
    sub = " & AUROC & BAcc & AUROC & BAcc & AUROC & BAcc & FNR & AUROC & BAcc & \\\\"
    rows = []
    e2v = va[(va.E == "E2") & (va.genre == "all")]
    for v in V9:
        cells = [cv("E2", "d_orig", "orig", v, k) for k in ["auroc", "bacc"]]
        cells += [cv("E2", "d_gathered", "d_orig", v, k) for k in ["auroc", "bacc"]]
        cells += [cv("E2", "d_spread", "d_orig", v, k) for k in ["auroc", "bacc", "fnr"]]
        cells += [cv("E2", "d_spread", "d_control", v, k) for k in ["auroc", "bacc"]]
        cells += [f"{e2v[e2v.verifier == v].set_index('cond').loc['d_orig', 'lat']:.0f}"]
        rows.append(v + " & " + " & ".join(cells) + " \\\\")
    out.append("%% BLOCK e2\n" + table(lang, "e2", "@{}l rr rr rrr rr r@{}", h1 + "\n" + cm + "\n" + sub, rows, "tab:e2", "\\scriptsize", "2.8pt"))
    # raw values per condition
    CN = [("E1", "orig-start", "E1 orig."), ("E1", "1024-start", "E1 1K"), ("E1", "2048-start", "E1 2K"),
          ("E1", "4096-start", "E1 4K"), ("E1", "4096-middle", "E1 4K mid."), ("E1", "4096-end", "E1 4K end"),
          ("E1", "8192-start", "E1 8K"), ("E2", "orig", "E2 unedited"), ("E2", "d_orig", "E2 baseline"),
          ("E2", "d_gathered", "E2 gathered"), ("E2", "d_spread", "E2 spread"), ("E2", "d_control", "E2 control")]
    if lang == "zh":
        CN = [(a, b, c.replace("orig.", "原文").replace("mid.", "中间").replace("end", "末尾").replace("unedited", "未编辑")
               .replace("baseline", "基线").replace("gathered", "聚拢").replace("spread", "分散").replace("control", "对照")) for a, b, c in CN]
    for part, vs in [(1, V9[:5]), (2, V9[5:])]:
        h1 = ("\\textbf{" + ("Condition" if lang == "en" else "条件") + "} & \\textbf{n} & " +
              " & ".join(f"\\multicolumn{{5}}{{c}}{{\\textbf{{{v.replace(', chunked', ' ch.').replace('Bespoke-MiniCheck-7B', 'Bespoke-7B').replace('AlignScore-large', 'AlignScore-l')}}}}}" for v in vs) + " \\\\")
        cm = " ".join(f"\\cmidrule(lr){{{3 + 5 * i}-{7 + 5 * i}}}" for i in range(len(vs)))
        sub = " & & " + " & ".join("AUC & BAcc & FNR & FPR & ms" for _ in vs) + " \\\\"
        rows = []
        all_ = va[va.genre == "all"]
        for E, c, lab in CN:
            cells = []
            for v in vs:
                z = all_[(all_.E == E) & (all_.cond == c) & (all_.verifier == v)].iloc[0]
                cells += [f1(z.auroc), f1(z.bacc), f1(z.fnr), f1(z.fpr), f"{z.lat:.0f}"]
            n = int(all_[(all_.E == E) & (all_.cond == c) & (all_.verifier == "ROUGE-L")].n.iloc[0])
            rows.append(lab + f" & {n:,}".replace(",", "{,}") + " & " + " & ".join(cells) + " \\\\")
        out.append(f"%% BLOCK eraw{part}\n" + table(lang, "eraw", "@{}l r " + "rrrrr" * len(vs) + "@{}", h1 + "\n" + cm + "\n" + sub, rows,
                                                    f"tab:e-raw{part}", "\\tiny", "1.6pt", resize=(lang == "zh")))
    Path(f"{TEX}_{lang}.tex").write_text("\n".join(out))
print("ok")

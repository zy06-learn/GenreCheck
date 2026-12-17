"""Raw-value versions of the RQ2-RQ4 difference tables, and the supplementary tables (EN and ZH).
Usage: MIRROR_DIR TEX_PREFIX   (MIRROR_DIR holds rq2_natural_20261213b, rq2_controlled_20261213, rq3_20261213b,
rq3raw_20261213, rq4_20261213, supp_20261213). Writes TEX_PREFIX_{en,zh}.tex with blocks '%% BLOCK name'."""
import json, sys
from pathlib import Path
import pandas as pd

M, TEX = Path(sys.argv[1]), sys.argv[2]
V = ["SummaC-Conv", "InFusE", "AlignScore-large", "Bespoke-MiniCheck-7B", "FactCG", "FactCC, chunked",
     "HHEM-2.1-Open", "Qwen3.5-9B", "Claude Sonnet 5.5", "ROUGE-L"]
V9 = [v for v in V if v != "Claude Sonnet 5.5"]
G = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GH = {"en": ["News", "Papers", "Reports", "Web", "Meet.", "Interv.", "Dial.", "Narr."],
      "zh": ["新闻", "论文", "报告", "网页", "会议", "访谈", "对话", "叙事"]}
GT = {"en": ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"],
      "zh": GH["zh"]}
DSN = {"ragtruth": "RAGTruth", "unisumeval": "UniSumEval", "expertqa": "ExpertQA", "msumbench": "MSumBench",
       "tofueval": "TofuEval", "diversesumm_longformfact": "DiverSumm", "circumstantial_inference": "Circ.\\ inference",
       "diasumfact": "DiaSumFact", "storysumm": "StorySumm", "koh22": "LongSum", "screeneval": "ScreenEval",
       "ramprasad24": "Zero-shot fact."}
SHV = {"Bespoke-MiniCheck-7B": "Bespoke-7B", "Claude Sonnet 5.5": "Claude", "AlignScore-large": "AlignScore-l",
       "FactCC, chunked": "FactCC ch.", "HHEM-2.1-Open": "HHEM-2.1", "Qwen3.5-9B": "Qwen-9B", "SummaC-Conv": "SummaC-C"}
short = lambda v: SHV.get(v, v)
f1 = lambda x: "--" if pd.isna(x) else f"{x:.1f}".replace("-0.0", "0.0")
neg = lambda s: s.replace("-", "$-$")
bold = lambda s, b: f"\\textbf{{{s}}}" if b else s
iv = lambda lo, hi: "{\\scriptsize[" + neg(f1(lo)) + ", " + neg(f1(hi)) + "]}"
ARR = lambda d: {1: "$^{\\uparrow}$", -1: "$^{\\downarrow}$"}.get(int(d), "\\phantom{$^{\\uparrow}$}")
VH = {"en": "Verifier", "zh": "核验器"}
DIMS = ["L1", "L2", "I1", "I2t", "I2s", "I3"]


def table(colspec, header, rows, cap, label, size="\\scriptsize", sep="3pt", resize=False):
    tab = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header, "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]
    if resize:
        tab = ["\\resizebox{\\linewidth}{!}{%"] + tab + ["}"]
    return "\n".join(["\\begin{table}[H]", "\\centering", size, f"\\setlength{{\\tabcolsep}}{{{sep}}}", *tab,
                      f"\\caption{{{cap}}}", f"\\label{{{label}}}", "\\end{table}", ""])


ct = pd.read_csv(M / "rq2_natural_20261213b/effects_contrast.csv")
ctr = pd.read_csv(M / "rq2_controlled_20261213/contrasts.csv")
ctr = ctr[ctr.genre == "all"]
VA = pd.read_csv(M / "rq2_controlled_20261213/values.csv")
VA = VA[VA.genre == "all"]
tp = pd.read_csv(M / "rq3_20261213b/transfer_pairs.csv")
tr = pd.read_csv(M / "rq3raw_20261213/transfer_raw.csv")
ma = pd.read_csv(M / "rq3_20261213b/matching.csv")
mr = pd.read_csv(M / "rq3raw_20261213/matching_raw.csv")
fr = pd.read_csv(M / "rq1_natural_20261203/analysis_v17/frontier_natural.csv")
fr = fr[fr.metric == "bacc"]
LATG = {(r.verifier, r.setting): r.latency_ms for _, r in fr.iterrows()}
orc = pd.read_csv(M / "rq4_20261213/oracle.csv")
sm = pd.read_csv(M / "rq4_20261213/combos_summary.csv")
gr = pd.read_csv(M / "rq4_20261213/combos_genre.csv")
ng = pd.read_csv(M / "rq4_20261213/newgenre.csv")
dc = pd.read_csv(M / "supp_20261213/dataset_cells.csv")
wd = pd.read_csv(M / "supp_20261213/within_dataset.csv")
sf = pd.read_csv(M / "supp_20261213/shared_failures.csv").set_index("set")
COMB = ["Global choice", "Global choice, fast", "Selection by genre", "Selection by genre, fast", "Selection by group",
        "Routing by genre and length", "Routing by genre and length, fast", "Routing with lexical coverage",
        "Routing with lexical coverage, fast", "Cascade"]
CN = {"en": {c: c for c in COMB}, "zh": {
    "Global choice": "全局选择", "Global choice, fast": "全局选择（快速）", "Selection by genre": "按体裁选择",
    "Selection by genre, fast": "按体裁选择（快速）", "Selection by group": "按迁移组选择",
    "Routing by genre and length": "按体裁和长度路由", "Routing by genre and length, fast": "按体裁和长度路由（快速）",
    "Routing with lexical coverage": "加词汇覆盖路由", "Routing with lexical coverage, fast": "加词汇覆盖路由（快速）",
    "Cascade": "级联"}}
SET = {"en": {"L1 low density": "L1 lowest density third", "L2 span above median": "L2 span above median",
              "I1 low coverage": "I1 lowest coverage third", "I2 target needs context": "I2 target needs context",
              "I2 all source units": "I2 all source units need context", "I3 derived": "I3 derived numbers"},
       "zh": {"L1 low density": "L1 密度最低三分之一", "L2 span above median": "L2 跨度高于中位数",
              "I1 low coverage": "I1 覆盖最低三分之一", "I2 target needs context": "I2 目标句需要上下文",
              "I2 all source units": "I2 来源单元全部需要上下文", "I3 derived": "I3 推导出的数字"}}

CAP = {"en": {
 "eff": "Quality on the easiest and the hardest stratum of each dimension at equal source length (AUROC and BAcc $\\times 100$; each cell: easiest/hardest). Strata (easiest/hardest): L1 highest/lowest density tertile; L2 one place/span above the median; I1 highest/lowest coverage tertile; I2 target does not/does need context; I2 source no unit/all units need context; I3 copied/derived figures. Bold: the hardest stratum differs from the easiest (95\\% bootstrap interval of the difference excludes zero). Latency is measured per genre and length bin, so at equal length it is the same for all strata. All strata with latency: Appendix~\\ref{app:rq2}.",
 "effr": "Direction of errors on the easiest and the hardest stratum of each dimension at equal source length (FNR and FPR $\\times 100$, at the threshold tuned on all genres; each cell: easiest/hardest). Strata and bold as in Table~\\ref{tab:eff}.",
 "e1": "E1, padding: each cell gives the value unpadded and padded with unrelated text of the same genre to 1K--8K tokens, on the same items, the original at the start ($\\times 100$; latency in ms per target, on all items scored). Bold: the padded value differs from the unpadded one (95\\% interval from resampling base sources excludes zero). HHEM-2.1-Open fails on 59 items at 8K (memory limit); its 8K cells compare the items it scored.",
 "e1pos": "E1, position at 4K: values when the original source is placed at the start, in the middle or at the end of the padding ($\\times 100$, the same items in every position). Bold: differs from the start (95\\% interval excludes zero).",
 "e2": "E2, moving: each cell gives a reference and a condition on the same items ($\\times 100$). Rewrite: the unedited source, then the source rewritten so that its passages stand alone, kept in the original order (the baseline); Gathered and Spread: the baseline, then the places holding the needed information gathered (span 0) or spread over the source; Spread vs.\\ control: the control, in which as many other sentences are moved as far, then spread. Latency: ms per target at the baseline. Bold: the condition differs from its reference (95\\% interval from resampling base sources excludes zero).",
 "summ": "Each genre as source (A) and as target (B) of transfer, averaged over its seven pairs (BAcc $\\times 100$). To and From: genres it transfers to and that transfer to it. As A: the BAcc on the target genre of the verifier chosen on this genre, and of the target genre's own best verifier. As B: the same on this genre. $\\tau$: mean ranking agreement over all fourteen pairs. Threshold: as B, the BAcc of the verifier chosen on A with this genre's own threshold and with A's threshold.",
 "pairs": "Transfer from genre A to genre B for every ordered pair (BAcc $\\times 100$; within the length bins both genres fill, except pairs marked *, which share no bin and use all targets). A-best: the verifier best on A among the ten main verifiers, with its BAcc on A and on B; B-best: the verifier best on B, with its BAcc on B; Loss: B-best's value minus A-best's value on B, with its 95\\% interval (the selection is re-made in every resample); Local: the same loss among the nine local verifiers; ms: latency on B of A-best (-- for Claude Sonnet 5.5); $\\tau$: Kendall $\\tau$ between the orders of the 18 local configurations on A and on B; Own and A thr.: A-best's BAcc on B with B's own threshold and with A's threshold. T: efficiency transfers (upper end of the loss interval below 2 points and $\\tau$ significantly positive).",
 "match": "Profile matching (BAcc $\\times 100$, common set): B-best is the verifier best on B, with its BAcc on B; Length and Matched give the verifier chosen on A after reweighting A to B's length distribution only, or to B's length and dimension distribution, with that verifier's BAcc on B; ESS: effective number of A targets after matching. Bold: the selection loss under matching differs from that under length reweighting (95\\% interval excludes zero).",
 "oracle": "Complementarity of the nine local verifiers (BAcc $\\times 100$, RQ1 decisions). Oracle: each target counted as correct when any verifier judges it correctly, an upper bound rather than a method. Best: the best single verifier on the set; the oracle exceeds it in every set (lowest lower end of the 95\\% interval of the difference: 12.1, reports). None and All: share of targets that no verifier and every verifier judges correctly (\\%); Claude: Claude Sonnet 5.5 for comparison.",
 "combos": "Combinations of the nine local verifiers (BAcc $\\times 100$; every choice fit on the training folds). Worst: worst-genre BAcc with its 95\\% interval; bold: differs from the worst genre of the global choice (95\\% interval of the difference excludes zero). Front.: genres in which the combination lies on or beyond the single-verifier frontier (in brackets: significantly below it); Tol.: genres within 2 points of the genre's best single verifier (upper end of the interval); Eff.: genres where it is also no slower; Worse: genres significantly worse than under the global choice; All and ms: BAcc and latency on all targets. Combinations output decisions, so AUROC is not defined.",
 "new": "A held-out genre given the verifier and threshold chosen on the other genres of its RQ3 transfer group, without its own labels (BAcc $\\times 100$). Own: selection with the genre's own labels; Global: the global choice. Bold: differs from the global choice (95\\% interval excludes zero).",
 "genre": "Combinations on each genre (BAcc, FNR and FPR $\\times 100$; ms per target). Gap: BAcc minus the single-verifier frontier at the same latency, with its 95\\% interval; Best: BAcc of the genre's best single verifier; E: efficient on the genre (within 2 points of the best single verifier by the upper end of the interval, at no higher latency).",
 "ds": "{m} of every verifier in every genre and source dataset on the natural distribution ($\\times 100$; threshold tuned on all genres). n: targets; Uns.: share of unsupported targets (\\%). --: fewer than 20 targets of a class.",
 "dstime": "Latency (ms per target) of every local verifier in every genre and source dataset: the mean over the cell's targets of the verifier's latency in the target's genre and length bin, where latency is measured. Claude Sonnet 5.5 is called through an API and has no comparable latency.",
 "within": "Genres inside {d}, which annotates many genres under one protocol (natural distribution; AUROC/BAcc $\\times 100$). All: the verifier on all of {d}; genre columns: on the genre's part of it. $^{\\uparrow}$/$^{\\downarrow}$ on BAcc: significantly higher/lower than on all of {d} (95\\% bootstrap interval excludes zero). FNR, FPR and latency of each cell: Appendix Tables~\\ref{tab:ds-fnr}--\\ref{tab:ds-time}.",
 "shared": "Targets judged wrongly by all nine local verifiers (RQ1 decisions). All wrong: number and share of the set's targets; Supp.: share of them that are supported (i.e.\\ rejected by all nine); of supp./of uns.: share of the set's supported and unsupported targets judged wrongly by all nine (\\%); Claude: share of the all-wrong targets that Claude Sonnet 5.5 judges correctly. Datasets with no all-wrong target are omitted.",
 "cases": "Targets judged wrongly by all ten verifiers. Source: the passage holding the target's information (excerpt).",
 "tol": "Robustness of the RQ3 and RQ4 conclusions to the tolerance fixed in advance (2 BAcc points). RQ3: transfer directions out of 56 (ten main verifiers; nine local verifiers in brackets) and those from or into papers or reports. RQ4: the most genres on which a combination is efficient (within the tolerance of the genre's best single verifier at no higher latency), with the combination, and the count for selection by genre.",
}, "zh": {
 "eff": "相同来源长度下各维度最易与最难分层上的质量（AUROC 与 BAcc，$\\times 100$；每格为最易/最难）。分层（最易/最难）：L1 密度最高/最低三分位；L2 只有一处/跨度高于中位数；I1 覆盖最高/最低三分位；I2 目标不需要/需要上下文；I2 源没有单元/全部单元需要上下文；I3 照抄/推导数字。加粗：最难分层与最易分层显著不同（差值的 95\\% bootstrap 区间不含零）。时延按体裁和长度区间测量，因此相同长度下各分层相同。全部分层及时延见附录~\\ref{app:rq2}。",
 "effr": "相同来源长度下各维度最易与最难分层上的错误方向（FNR 与 FPR，$\\times 100$，使用在全部体裁上调好的阈值；每格为最易/最难）。分层与加粗同表~\\ref{tab:eff}。",
 "e1": "E1 填充：每格给出同一批条目未填充和用同体裁无关文本填充到 1K--8K token（原文在开头）时的取值（$\\times 100$；时延为每个目标句的毫秒数，基于所有得到分数的条目）。加粗：填充后的值与未填充时显著不同（对基础条目的来源重抽样得到的 95\\% 区间不含零）。HHEM-2.1-Open 在 8K 时有 59 个条目因显存上限失败；其 8K 各格只比较它得到分数的条目。",
 "e1pos": "E1 4K 时的位置：原文放在填充文本开头、中间或末尾时的取值（$\\times 100$，各位置为同一批条目）。加粗：与放在开头时显著不同（95\\% 区间不含零）。",
 "e2": "E2 移动：每格给出同一批条目上的参照与条件（$\\times 100$）。改写：未编辑来源，然后是改写后各段可独立理解且保持原顺序的来源（基线）；聚拢和分散：基线，然后是把所需信息所在之处聚拢（跨度为 0）或分散到全文；分散对对照：对照（移动同样多的其他句子、同样的距离），然后是分散。时延：基线时每个目标句的毫秒数。加粗：条件与其参照显著不同（对基础条目的来源重抽样得到的 95\\% 区间不含零）。",
 "summ": "各体裁作为迁移来源（A）和目标（B），对其七个体裁对平均（BAcc，$\\times 100$）。迁出和迁入：它能迁移到的体裁数和能迁移到它的体裁数。作为 A：在本体裁上选出的核验器在目标体裁上的 BAcc，以及目标体裁自身最好的核验器的 BAcc。作为 B：本体裁上的同样两个值。$\\tau$：全部十四个体裁对的平均排序一致性。阈值：作为 B 时，在 A 上选出的核验器用本体裁自身阈值和用 A 的阈值的 BAcc。",
 "pairs": "每个有序体裁对从体裁 A 到体裁 B 的迁移（BAcc，$\\times 100$；在两个体裁共有的长度区间内计算，标 * 的体裁对没有共有区间，使用全部目标句）。A 最优：十个主要核验器中在 A 上最好的核验器，附其在 A 和 B 上的 BAcc；B 最优：在 B 上最好的核验器及其在 B 上的 BAcc；损失：B 最优的值减 A 最优在 B 上的值，附 95\\% 区间（每次重抽样都重新选择）；本地：九个本地核验器中的同一损失；ms：A 最优在 B 上的时延（Claude Sonnet 5.5 记为 --）；$\\tau$：18 个本地配置在 A 与 B 上排序的 Kendall $\\tau$；自身与 A 阈值：A 最优在 B 上用 B 自身阈值和用 A 阈值的 BAcc。T：效率可以迁移（损失区间上端低于 2 个百分点，且 $\\tau$ 显著为正）。",
 "match": "画像匹配（BAcc，$\\times 100$，共同集合）：B 最优为在 B 上最好的核验器及其在 B 上的 BAcc；长度和匹配给出把 A 只按 B 的长度分布、或按 B 的长度与维度分布重新加权后在 A 上选出的核验器，以及它在 B 上的 BAcc；ESS：匹配后 A 的有效目标句数。加粗：匹配后的选择损失与只按长度加权时显著不同（95\\% 区间不含零）。",
 "oracle": "九个本地核验器的互补性（BAcc，$\\times 100$，RQ1 判定）。Oracle：只要有一个核验器判断正确就算正确，是上界而不是方法。最优：该集合上最好的单个核验器；Oracle 在每个集合上都高于它（差值 95\\% 区间下端最低为 12.1，报告）。无一正确和全部正确：没有核验器和所有核验器都判断正确的目标句占比（\\%）；Claude：Claude Sonnet 5.5，用于比较。",
 "combos": "九个本地核验器的组合（BAcc，$\\times 100$；所有选择都在训练折上拟合）。最差：最差体裁的 BAcc 及 95\\% 区间；加粗：与全局选择的最差体裁显著不同（差值 95\\% 区间不含零）。前沿：组合位于单核验器前沿上或之外的体裁数（括号内为显著低于前沿的体裁数）；容差：与该体裁最好的单核验器相差不超过 2 个点的体裁数（按区间上端）；高效：同时不更慢的体裁数；变差：显著差于全局选择的体裁；全部和 ms：全部目标句上的 BAcc 和时延。组合输出的是判定，因此 AUROC 没有定义。",
 "new": "被留出的体裁使用在其 RQ3 迁移组其他体裁上选定的核验器和阈值，不使用自身标注（BAcc，$\\times 100$）。自身：用该体裁自身标注选择；全局：全局选择。加粗：与全局选择显著不同（95\\% 区间不含零）。",
 "genre": "各组合在每个体裁上的结果（BAcc、FNR 和 FPR，$\\times 100$；ms 为每个目标句的时延）。差距：BAcc 减去相同时延下单核验器前沿的值，附 95\\% 区间；最优：该体裁最好的单核验器的 BAcc；E：在该体裁上高效（按区间上端与最好的单核验器相差不超过 2 个点，且时延不更高）。",
 "ds": "自然分布下每个核验器在每个体裁与来源数据集上的 {m}（$\\times 100$；使用在全部体裁上调好的阈值）。n：目标句数；无依据：无依据目标句占比（\\%）。--：某一类目标句少于 20 个。",
 "dstime": "每个本地核验器在每个体裁与来源数据集上的时延（每个目标句的毫秒数）：该格目标句在其体裁与长度区间内的时延的平均，时延按体裁与长度区间测量。Claude Sonnet 5.5 通过 API 调用，没有可比的时延。",
 "within": "{d} 内部的各体裁；{d} 用同一套规程标注多个体裁（自然分布；AUROC/BAcc，$\\times 100$）。全部：核验器在整个 {d} 上的值；体裁列：在其中该体裁部分上的值。BAcc 上的 $^{\\uparrow}$/$^{\\downarrow}$：显著高于/低于整个 {d}（95\\% bootstrap 区间不含零）。各格的 FNR、FPR 与时延见附录表~\\ref{tab:ds-fnr}--\\ref{tab:ds-time}。",
 "shared": "九个本地核验器全部判错的目标句（RQ1 判定）。全部判错：数量及占该集合目标句的比例；有依据：其中有依据的比例（即被九个核验器全部拒绝）；占有依据/占无依据：该集合有依据和无依据目标句中被九个核验器全部判错的比例（\\%）；Claude：全部判错的目标句中 Claude Sonnet 5.5 判对的比例。没有全部判错目标句的数据集不列出。",
 "cases": "十个核验器全部判错的目标句。来源：包含目标句信息的段落（节选）。",
 "tol": "RQ3 与 RQ4 的结论对事先固定的容差（2 个 BAcc 点）的稳健性。RQ3：56 个方向中可以迁移的方向数（十个主要核验器；括号内为九个本地核验器），以及其中从论文或报告迁出、或迁入论文或报告的方向数。RQ4：一个组合最多在几个体裁上高效（与该体裁最好的单核验器相差在容差内且时延不更高），以及对应的组合；按体裁选择的体裁数。",
}}
MN = {"en": {"auroc": "AUROC", "bacc": "BAcc", "fnr": "FNR", "fpr": "FPR"}, "zh": {"auroc": "AUROC", "bacc": "BAcc", "fnr": "FNR", "fpr": "FPR"}}


def cpair(E, a, b, v, k):
    return ctr[(ctr.E == E) & (ctr.a == a) & (ctr.b == b) & (ctr.verifier == v)].iloc[0]


for lang in ["en", "zh"]:
    out = []
    gh = GH[lang]
    gn = dict(zip(G, GT[lang]))
    C = CAP[lang]
    # ---------------------------------------------------------- RQ2 effects, raw easy/hard
    for key, mets, lab in [("eff", ["auroc", "bacc"], "tab:eff"), ("effr", ["fnr", "fpr"], "tab:eff-rates")]:
        h1 = f"\\textbf{{{VH[lang]}}} & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{D.replace('I2t', 'I2 tgt').replace('I2s', 'I2 src')}}}}}" for D in DIMS) + " \\\\"
        cm = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(6))
        sub = " & " + " & ".join(" & ".join(m.upper() if m != "bacc" else "BAcc" for m in mets) for _ in DIMS) + " \\\\"
        rows = []
        for v in V:
            cells = []
            for D in DIMS:
                for m in mets:
                    src = {"fnr": "tpr", "fpr": "tnr"}.get(m, m)
                    z = ct[(ct.verifier == v) & (ct.dim == D) & (ct.metric == src)].iloc[0]
                    e, h = (z.easy_value, z.hard_value) if m in ("auroc", "bacc") else (100 - z.easy_value, 100 - z.hard_value)
                    cells.append(f"{f1(e)}/{bold(f1(h), z.d_sig)}")
            rows.append(v + " & " + " & ".join(cells) + " \\\\")
        out.append(f"%% BLOCK {key}\n" + table("@{}l " + "rr" * 6 + "@{}", h1 + "\n" + cm + "\n" + sub, rows, C[key], lab, "\\scriptsize", "2pt", resize=True))
    # ---------------------------------------------------------- E1 raw (each cell: unpadded/padded, on the same items)
    o_ = "orig." if lang == "en" else "原文"
    h1 = (f"\\textbf{{{VH[lang]}}} & \\multicolumn{{4}}{{c}}{{\\textbf{{AUROC}}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{BAcc}}}} & "
          "\\multicolumn{2}{c}{\\textbf{8K}} & \\multicolumn{2}{c}{\\textbf{ms}} \\\\")
    cm = "\\cmidrule(lr){2-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}"
    sub = f" & 1K & 2K & 4K & 8K & 4K & 8K & FNR & FPR & {o_} & 8K \\\\"
    rows = []
    for v in V9:
        cells = []
        for L in [1024, 2048, 4096, 8192]:
            z = cpair("E1", f"{L}-start", "orig-start", v, "")
            cells.append(f"{f1(z.auroc_b)}/{bold(f1(z.auroc_a), z.auroc_sig)}")
        for L in [4096, 8192]:
            z = cpair("E1", f"{L}-start", "orig-start", v, "")
            cells.append(f"{f1(z.bacc_b)}/{bold(f1(z.bacc_a), z.bacc_sig)}")
        r8 = cpair("E1", "8192-start", "orig-start", v, "")
        cells += [f"{f1(r8.fnr_b)}/{bold(f1(r8.fnr_a), r8.fnr_sig)}", f"{f1(r8.fpr_b)}/{bold(f1(r8.fpr_a), r8.fpr_sig)}"]
        z = VA[(VA.E == "E1") & (VA.verifier == v)].set_index("cond")
        cells += [f"{z.loc['orig-start', 'lat']:.0f}", f"{z.loc['8192-start', 'lat']:.0f}"]
        rows.append(v + " & " + " & ".join(cells) + " \\\\")
    out.append("%% BLOCK e1\n" + table("@{}l rrrr rr rr rr@{}", h1 + "\n" + cm + "\n" + sub, rows, C["e1"], "tab:e1", "\\scriptsize", "2.4pt", resize=True))
    P = {"en": ["Start", "Middle", "End"], "zh": ["开头", "中间", "末尾"]}[lang]
    h1 = f"\\textbf{{{VH[lang]}}} & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{p}}}}}" for p in P) + " \\\\"
    cm = "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}"
    sub = " & AUROC & BAcc & AUROC & BAcc & AUROC & BAcc \\\\"
    rows = []
    for v in V9:
        zm, ze = cpair("E1", "4096-middle", "4096-start", v, ""), cpair("E1", "4096-end", "4096-start", v, "")
        cells = [f1(zm.auroc_b), f1(zm.bacc_b), bold(f1(zm.auroc_a), zm.auroc_sig), bold(f1(zm.bacc_a), zm.bacc_sig),
                 bold(f1(ze.auroc_a), ze.auroc_sig), bold(f1(ze.bacc_a), ze.bacc_sig)]
        rows.append(v + " & " + " & ".join(cells) + " \\\\")
    out.append("%% BLOCK e1pos\n" + table("@{}l rr rr rr@{}", h1 + "\n" + cm + "\n" + sub, rows, C["e1pos"], "tab:e1-pos", "\\scriptsize", "4pt"))
    # ---------------------------------------------------------- E2 raw (each cell: reference/condition, on the same items)
    T = {"en": ["Rewrite", "Gathered", "Spread", "Spread vs.\\ control"], "zh": ["改写", "聚拢", "分散", "分散对对照"]}[lang]
    h1 = (f"\\textbf{{{VH[lang]}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{T[0]}}}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{T[1]}}}}} & "
          f"\\multicolumn{{3}}{{c}}{{\\textbf{{{T[2]}}}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{T[3]}}}}} & \\textbf{{ms}} \\\\")
    cm = "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-8} \\cmidrule(lr){9-10}"
    sub = " & AUROC & BAcc & AUROC & BAcc & AUROC & BAcc & FNR & AUROC & BAcc & \\\\"
    rows = []
    pc = lambda z, k: f"{f1(z[k + '_b'])}/{bold(f1(z[k + '_a']), z[k + '_sig'])}"
    for v in V9:
        zr = cpair("E2", "d_orig", "orig", v, ""); zg = cpair("E2", "d_gathered", "d_orig", v, "")
        zs = cpair("E2", "d_spread", "d_orig", v, ""); zc = cpair("E2", "d_spread", "d_control", v, "")
        cells = [pc(zr, "auroc"), pc(zr, "bacc"), pc(zg, "auroc"), pc(zg, "bacc"), pc(zs, "auroc"), pc(zs, "bacc"),
                 pc(zs, "fnr"), pc(zc, "auroc"), pc(zc, "bacc")]
        z = VA[(VA.E == "E2") & (VA.verifier == v)].set_index("cond")
        cells.append(f"{z.loc['d_orig', 'lat']:.0f}")
        rows.append(v + " & " + " & ".join(cells) + " \\\\")
    out.append("%% BLOCK e2\n" + table("@{}l rr rr rrr rr r@{}", h1 + "\n" + cm + "\n" + sub, rows, C["e2"], "tab:e2", "\\scriptsize", "2.4pt", resize=True))
    # ---------------------------------------------------------- RQ3 summary, raw
    m3 = tp.merge(tr, on=["A", "B"])
    hdr = {"en": "\\textbf{Genre} & \\textbf{To} & \\textbf{From} & \\multicolumn{2}{c}{\\textbf{As A}} & \\multicolumn{2}{c}{\\textbf{As B}} & $\\boldsymbol{\\tau}$ & \\multicolumn{2}{c}{\\textbf{Threshold}} \\\\\n\\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){9-10}\n & & & chosen & best & chosen & best & & own & A's \\\\",
           "zh": "\\textbf{体裁} & \\textbf{迁出} & \\textbf{迁入} & \\multicolumn{2}{c}{\\textbf{作为 A}} & \\multicolumn{2}{c}{\\textbf{作为 B}} & $\\boldsymbol{\\tau}$ & \\multicolumn{2}{c}{\\textbf{阈值}} \\\\\n\\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){9-10}\n & & & 选出 & 最优 & 选出 & 最优 & & 自身 & A 的 \\\\"}[lang]
    rows = []
    for g in G:
        o, i_ = m3[m3.A == g], m3[m3.B == g]
        tau = pd.concat([o.tau_bacc, i_.tau_bacc]).mean()
        rows.append(f"{gh[G.index(g)]} & {int(o.transfers.sum())} & {int(i_.transfers.sum())} & {f1(o.main_A_best_on_B.mean())} & {f1(o.main_B_best_on_B.mean())} & "
                    f"{f1(i_.main_A_best_on_B.mean())} & {f1(i_.main_B_best_on_B.mean())} & {tau:.2f} & {f1(i_.thr_own_B.mean())} & {f1(i_.thr_from_A_B.mean())} \\\\")
    out.append("%% BLOCK summ3\n" + table("@{}l rr rr rr r rr@{}", hdr, rows, C["summ"], "tab:transfer-summary", "\\footnotesize", "4pt"))
    # ---------------------------------------------------------- RQ3 pairs, raw
    for part, As in [(1, G[:4]), (2, G[4:])]:
        hdr = {"en": "\\textbf{A} & \\textbf{B} & \\multicolumn{3}{c}{\\textbf{A-best}} & \\multicolumn{2}{c}{\\textbf{B-best}} & \\textbf{Loss} & \\textbf{Local} & \\textbf{ms} & $\\boldsymbol{\\tau}$ & \\textbf{Own} & \\textbf{A thr.} & \\textbf{T} \\\\\n\\cmidrule(lr){3-5} \\cmidrule(lr){6-7}\n & & & on A & on B & & on B & & & & & & & \\\\",
               "zh": "\\textbf{A} & \\textbf{B} & \\multicolumn{3}{c}{\\textbf{A 最优}} & \\multicolumn{2}{c}{\\textbf{B 最优}} & \\textbf{损失} & \\textbf{本地} & \\textbf{ms} & $\\boldsymbol{\\tau}$ & \\textbf{自身} & \\textbf{A 阈值} & \\textbf{T} \\\\\n\\cmidrule(lr){3-5} \\cmidrule(lr){6-7}\n & & & 在 A & 在 B & & 在 B & & & & & & & \\\\"}[lang]
        rows = []
        for A in As:
            for i, (_, r) in enumerate(m3[m3.A == A].iterrows()):
                lat = LATG.get((r.best_A_bacc_main, r.B))
                rows.append(" & ".join([gh[G.index(A)] if i == 0 else "", gh[G.index(r.B)] + ("" if r.controlled else "*"),
                                        short(r.main_A_best), f1(r.main_A_best_on_A), f1(r.main_A_best_on_B),
                                        short(r.main_B_best), f1(r.main_B_best_on_B),
                                        f"{f1(r.loss_bacc_main)} {iv(r.loss_bacc_main_lo, r.loss_bacc_main_hi)}",
                                        f1(r.loss_bacc_local), "--" if lat is None or pd.isna(lat) else f"{lat:.0f}",
                                        f"{r.tau_bacc:.2f}", f1(r.thr_own_B), f1(r.thr_from_A_B), "T" if r.transfers else ""]) + " \\\\")
            rows.append("\\addlinespace[2pt]")
        rows.pop()
        out.append(f"%% BLOCK pairs{part}\n" + table("@{}ll lrr lr l r r r rr c@{}", hdr, rows, C["pairs"], f"tab:pairs{part}", "\\scriptsize", "2.2pt", resize=True))
    # ---------------------------------------------------------- RQ3 matching, raw
    mm = ma.merge(mr, on=["A", "B"])
    hdr = {"en": "\\textbf{A} & \\textbf{B} & \\multicolumn{2}{c}{\\textbf{B-best}} & \\multicolumn{2}{c}{\\textbf{Length}} & \\multicolumn{2}{c}{\\textbf{Matched}} & \\textbf{ESS} \\\\",
           "zh": "\\textbf{A} & \\textbf{B} & \\multicolumn{2}{c}{\\textbf{B 最优}} & \\multicolumn{2}{c}{\\textbf{长度}} & \\multicolumn{2}{c}{\\textbf{匹配}} & \\textbf{ESS} \\\\"}[lang]
    rows = []
    for _, r in mm.iterrows():
        vals = {v: r[f"B:{v}"] for v in V}
        bb = max(vals, key=vals.get)
        rows.append(f"{gh[G.index(r.A)]} & {gh[G.index(r.B)]} & {short(bb)} & {f1(vals[bb])} & {short(r.bacc_length_sel)} & {f1(vals[r.bacc_length_sel])} & "
                    f"{short(r.bacc_matched_sel)} & {bold(f1(vals[r.bacc_matched_sel]), r.bacc_d_sig)} & {r.ess:.0f} \\\\")
    out.append("%% BLOCK match\n" + table("@{}ll lr lr lr r@{}", hdr, rows, C["match"], "tab:matching", "\\scriptsize", "4pt"))
    # ---------------------------------------------------------- RQ4 oracle without the gap column
    hdr = {"en": "\\textbf{Set} & \\textbf{n} & \\textbf{Oracle} & \\textbf{Best} & & \\textbf{None} & \\textbf{All} & \\textbf{Claude} \\\\",
           "zh": "\\textbf{集合} & \\textbf{n} & \\textbf{Oracle} & \\textbf{最优} & & \\textbf{无一正确} & \\textbf{全部正确} & \\textbf{Claude} \\\\"}[lang]
    rows = []
    first_str = orc.set[orc.set.str.startswith("stratum:")].iloc[0]
    for _, r in orc.iterrows():
        kind, _, nm = r.set.partition(":")
        name = ("All genres" if lang == "en" else "全部体裁") if r.set == "all" else (gn[nm] if kind == "genre" else SET[lang][nm])
        if r.set in ("genre:news", first_str):
            rows.append("\\addlinespace[2pt]")
        n = f"{r.n:,}".replace(",", "{,}")
        rows.append(f"{name} & {n} & {f1(r.oracle_bacc)} & {short(r.best_single)} & {f1(r.best_single_bacc)} & {f1(r.all_wrong_share)} & {f1(r.all_right_share)} & {f1(r.claude_bacc)} \\\\")
    out.append("%% BLOCK oracle\n" + table("@{}l r r lr rr r@{}", hdr, rows, C["oracle"], "tab:oracle", "\\scriptsize", "3.5pt"))
    # ---------------------------------------------------------- RQ4 combos without delta
    hdr = {"en": "\\textbf{Combination} & \\textbf{Worst} & & \\textbf{Front.} & \\textbf{Tol.} & \\textbf{Eff.} & \\textbf{Worse} & \\textbf{All} & \\textbf{ms} \\\\",
           "zh": "\\textbf{组合} & \\textbf{最差} & & \\textbf{前沿} & \\textbf{容差} & \\textbf{高效} & \\textbf{变差} & \\textbf{全部} & \\textbf{ms} \\\\"}[lang]
    rows = []
    for c in COMB:
        r = sm[sm.combo == c].iloc[0]
        z = gr[gr.combo == c]
        nsb = int((z.frontier_gap_hi < 0).sum())
        worse = "" if pd.isna(r.genres_worse_than_global) else ", ".join(gn[x] for x in r.genres_worse_than_global.split())
        w = bold(f1(r.worst_bacc), bool(r.d_worst_sig) and c != "Global choice")
        rows.append(f"{CN[lang][c]} & {w} {iv(r.worst_lo, r.worst_hi)} & {gn[r.worst_genre]} & {r.n_on_frontier} ({nsb}) & {r.n_within_tol} & {r.n_efficient} & {worse} & {f1(r.bacc_all)} & {r.latency_all_ms:.0f} \\\\")
    out.append("%% BLOCK combos\n" + table("@{}l ll c c c p{3.8cm} r r@{}", hdr, rows, C["combos"], "tab:combos", "\\scriptsize", "3pt", resize=True))
    # ---------------------------------------------------------- RQ4 new genre without delta
    hdr = {"en": "\\textbf{Held out} & \\textbf{Chosen on} & \\textbf{Verifier} & \\textbf{BAcc} & \\textbf{ms} & \\textbf{Own} & \\textbf{Global} \\\\",
           "zh": "\\textbf{留出体裁} & \\textbf{选择依据} & \\textbf{核验器} & \\textbf{BAcc} & \\textbf{ms} & \\textbf{自身} & \\textbf{全局} \\\\"}[lang]
    rows = []
    for _, r in ng.iterrows():
        src = ", ".join(gn[x] for x in r.source_genres.split()) if r.source_genres != "all other genres" else ("all others" if lang == "en" else "其余全部")
        rows.append(f"{gn[r.genre]} & {src} & {short(r.chosen)} & {bold(f1(r.bacc), r.d_hi < 0 or r.d_lo > 0)} & {r.latency_ms:.0f} & {f1(r.own_labels_bacc)} & {f1(r.global_bacc)} \\\\")
    out.append("%% BLOCK new\n" + table("@{}l p{3.4cm} l r r r r@{}", hdr, rows, C["new"], "tab:newgenre", "\\scriptsize", "3.5pt"))
    # ---------------------------------------------------------- RQ4 per-genre, Best instead of Below
    hdr = {"en": "\\textbf{Combination} & \\textbf{Genre} & \\textbf{BAcc} & \\textbf{FNR} & \\textbf{FPR} & \\textbf{ms} & \\textbf{Gap} & \\textbf{Best} & \\textbf{E} \\\\",
           "zh": "\\textbf{组合} & \\textbf{体裁} & \\textbf{BAcc} & \\textbf{FNR} & \\textbf{FPR} & \\textbf{ms} & \\textbf{差距} & \\textbf{最优} & \\textbf{E} \\\\"}[lang]
    for part, cs in [(1, COMB[:5]), (2, COMB[5:])]:
        rows = []
        for c in cs:
            for i, g in enumerate(G):
                r = gr[(gr.combo == c) & (gr.genre == g)].iloc[0]
                rows.append(f"{CN[lang][c] if i == 0 else ''} & {gn[g]} & {f1(r.bacc)} {iv(r.bacc_lo, r.bacc_hi)} & {f1(r.fnr)} & {f1(r.fpr)} & {r.latency_ms:.0f} & {neg(f1(r.frontier_gap))} {iv(r.frontier_gap_lo, r.frontier_gap_hi)} & {f1(r.best_single_bacc)} & {'E' if r.efficient else ''} \\\\")
            rows.append("\\addlinespace[2pt]")
        rows.pop()
        out.append(f"%% BLOCK genre{part}\n" + table("@{}ll l rr r l r c@{}", hdr, rows, C["genre"], f"tab:combos-genre{part}", "\\scriptsize", "3pt"))
    # ---------------------------------------------------------- dataset cells
    cells = dc[["genre", "dataset", "n", "unsup_share"]].drop_duplicates()
    nun = lambda r: round(r.n * r.unsup_share / 100)
    VC = [short(v) for v in V]
    for m, lab in [("auroc", "tab:ds-auroc"), ("bacc", "tab:ds-bacc"), ("fnr", "tab:ds-fnr"), ("fpr", "tab:ds-fpr"), ("time", "tab:ds-time")]:
        vs = V9 if m == "time" else V
        hdr = (("\\textbf{Genre} & \\textbf{Dataset}" if lang == "en" else "\\textbf{体裁} & \\textbf{数据集}") + " & \\textbf{n} & \\textbf{" +
               ("Uns." if lang == "en" else "无依据") + "} & " + " & ".join(f"\\textbf{{{short(v)}}}" for v in vs) + " \\\\")
        rows = []
        for g in G:
            cg = cells[cells.genre == g]
            for i, (_, r) in enumerate(cg.iterrows()):
                small = min(nun(r), r.n - nun(r)) < 20
                z = dc[(dc.genre == g) & (dc.dataset == r.dataset)].set_index("verifier")
                if m == "time":
                    vals = [f"{z.loc[v, 'latency_ms']:.0f}" for v in vs]
                else:
                    vals = ["--" if small else f1(z.loc[v, m]) for v in vs]
                n = f"{r.n:,}".replace(",", "{,}")
                rows.append(f"{gn[g] if i == 0 else ''} & {DSN[r.dataset]} & {n} & {f1(r.unsup_share)} & " + " & ".join(vals) + " \\\\")
            rows.append("\\addlinespace[2pt]")
        rows.pop()
        cap = C["dstime"] if m == "time" else C["ds"].replace("{m}", MN[lang][m])
        out.append(f"%% BLOCK ds{m}\n" + table("@{}ll rr " + "r" * len(vs) + "@{}", hdr, rows, cap, lab, "\\scriptsize", "2.4pt", resize=True))
    # ---------------------------------------------------------- within one dataset
    for ds, lab in [("unisumeval", "tab:within-uni"), ("msumbench", "tab:within-msum")]:
        z = wd[wd.dataset == ds]
        gl = [g for g in G if g in set(z.genre)]
        hdr = (f"\\textbf{{{VH[lang]}}} & \\textbf{{{'All' if lang == 'en' else '全部'}}} & " + " & ".join(f"\\textbf{{{gh[G.index(g)]}}}" for g in gl) + " \\\\")
        rows = []
        for v in V:
            x = z[z.verifier == v].set_index("genre")
            allv = f"{f1(x.ds_auroc.iloc[0])}/{f1(x.ds_bacc.iloc[0])}"
            rows.append(v + f" & {allv} & " + " & ".join(f"{f1(x.loc[g, 'auroc'])}/{f1(x.loc[g, 'bacc'])}{ARR(x.loc[g, 'bacc_dir'])}" for g in gl) + " \\\\")
        x0 = z[z.verifier == V[0]].set_index("genre")
        ntot = int(dc[(dc.dataset == ds)].drop_duplicates("genre").n.sum())
        rows.append("\\midrule\n" + ("Targets" if lang == "en" else "目标句数") + f" & {ntot:,}".replace(",", "{,}") + " & " + " & ".join(f"{int(x0.loc[g, 'n']):,}".replace(",", "{,}") for g in gl) + " \\\\")
        rows.append(("Unsupported (\\%)" if lang == "en" else "无依据（\\%）") + " & " + f1(dc[dc.dataset == ds].drop_duplicates('genre').eval('n*unsup_share').sum() / ntot) + " & " + " & ".join(f1(x0.loc[g, 'unsup_share']) for g in gl) + " \\\\")
        dn = DSN[ds]
        out.append(f"%% BLOCK within{ds}\n" + table("@{}l r " + "r" * len(gl) + "@{}", hdr, rows, C["within"].replace("{d}", dn), lab, "\\scriptsize", "2.6pt", resize=True))
    # ---------------------------------------------------------- shared failures
    hdr = {"en": "\\textbf{Set} & \\textbf{n} & \\multicolumn{2}{c}{\\textbf{All wrong}} & \\textbf{Supp.} & \\textbf{of supp.} & \\textbf{of uns.} & \\textbf{Claude} \\\\",
           "zh": "\\textbf{集合} & \\textbf{n} & \\multicolumn{2}{c}{\\textbf{全部判错}} & \\textbf{有依据} & \\textbf{占有依据} & \\textbf{占无依据} & \\textbf{Claude} \\\\"}[lang]
    rows = []
    sets = [("all", "All" if lang == "en" else "全部")] + [(f"genre:{g}", gn[g]) for g in G] + \
           [(f"dataset:{d_}", DSN[d_]) for d_ in sorted(DSN, key=lambda k: -sf.loc[f'dataset:{k}', 'all_wrong']) if sf.loc[f"dataset:{d_}", "all_wrong"] > 0]
    for i, (k, nm) in enumerate(sets):
        if i in (1, 9):
            rows.append("\\addlinespace[2pt]")
        r = sf.loc[k]
        n = f"{int(r.n):,}".replace(",", "{,}")
        rows.append(f"{nm} & {n} & {int(r.all_wrong):,} & {f1(r.all_wrong_share)} & {f1(r.supported_share_of_all_wrong)} & {f1(r.all_wrong_share_supported)} & {f1(r.all_wrong_share_unsupported)} & {f1(r.claude_right_share_of_all_wrong)} \\\\".replace("2,434", "2{,}434").replace("2,184", "2{,}184").replace("2,087", "2{,}087"))
    out.append("%% BLOCK shared\n" + table("@{}l r rr r rr r@{}", hdr, rows, C["shared"], "tab:shared", "\\scriptsize", "4pt"))
    # ---------------------------------------------------------- tolerance robustness
    rows = []
    for tol in [1, 2, 3, 5]:
        ok = (tp.loss_bacc_main_hi < tol) & tp.tau_bacc_pos
        okl = (tp.loss_bacc_local_hi < tol) & tp.tau_bacc_pos
        pr_ = (ok & (tp.A.isin(["papers", "reports"]) | tp.B.isin(["papers", "reports"]))).sum()
        g2 = gr.copy()
        g2["e"] = (g2.below_best_hi < tol) & (g2.latency_ms <= g2.best_single_ms + 1e-9)
        cnt = g2[g2.combo.isin(COMB)].groupby("combo").e.sum()
        best = cnt.max()
        who = ", ".join(CN[lang][c] for c in COMB if cnt[c] == best)
        rows.append(f"{tol} & {int(ok.sum())} ({int(okl.sum())}) & {int(pr_)} & {int(best)} & {who} & {int(cnt['Selection by genre'])} \\\\")
    hdr = {"en": "\\textbf{Tolerance} & \\multicolumn{2}{c}{\\textbf{RQ3 transfer directions}} & \\multicolumn{3}{c}{\\textbf{RQ4 genres efficient}} \\\\\n\\cmidrule(lr){2-3} \\cmidrule(lr){4-6}\n & all & papers/reports & most & combination & by genre \\\\",
           "zh": "\\textbf{容差} & \\multicolumn{2}{c}{\\textbf{RQ3 可迁移方向}} & \\multicolumn{3}{c}{\\textbf{RQ4 高效体裁数}} \\\\\n\\cmidrule(lr){2-3} \\cmidrule(lr){4-6}\n & 全部 & 论文/报告 & 最多 & 组合 & 按体裁 \\\\"}[lang]
    out.append("%% BLOCK tol\n" + table("@{}r rr r p{5.2cm} r@{}", hdr, rows, C["tol"], "tab:tol", "\\scriptsize", "4pt"))
    Path(f"{TEX}_{lang}.tex").write_text("\n".join(out))
print("ok")

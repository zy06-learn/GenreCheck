"""Build the RQ1 part of Benchmark Results (EN and ZH) from the v5 analysis. Usage: build_rq1_results_v5.py V5 EN_TEX ZH_TEX"""
import sys
import pandas as pd

V, EN, ZH = sys.argv[1:4]
o = pd.read_csv(f"{V}/overall.csv"); g = pd.read_csv(f"{V}/genre_gaps.csv"); c = pd.read_csv(f"{V}/length_cells.csv")
rk = pd.read_csv(f"{V}/rankings.csv"); t = pd.read_csv(f"{V}/transfer.csv")
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GEN = {"en": ["News", "Papers", "Reports", "Web", "Meet.", "Interv.", "Dial.", "Narr."],
       "zh": ["新闻", "论文", "报告", "网页", "会议", "访谈", "对话", "叙事"]}
GFULL = {"en": ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"], "zh": GEN["zh"]}
BINS = ["<=512", "512-1K", "1-2K", "2-4K", "4-8K", ">8K"]
BLAB = [r"$\le$512", "0.5--1K", "1--2K", "2--4K", "4--8K", r"$>$8K"]
FT = ["SummaC-Conv", "InFusE", "AlignScore-large", "MiniCheck-FT5", "Bespoke-MiniCheck-7B", "FactCG", "FactCC, chunked", "HHEM-2.1-Open"]
GROUPS = [(FT, {"en": "Fine-tuned checkers", "zh": "微调核验器"}),
          (["Qwen3.8-27B", "Claude Sonnet 5.5"], {"en": "Prompted LLM judges", "zh": "提示式 LLM 判断器"}),
          (["ROUGE-L"], {"en": "Lexical baseline", "zh": "词汇基线"})]
ROWS = [n for names, _ in GROUPS for n in names if n in set(o.verifier)]
f3 = lambda x: "--" if pd.isna(x) else (f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else "$-$" + f"{-x:.3f}".replace("0.", ".", 1))
e2 = lambda x: "--" if pd.isna(x) else f"{x:.2f}"
e1 = lambda x: "--" if pd.isna(x) else (f"+{x:.1f}" if x >= 0 else f"$-${-x:.1f}")
p1 = lambda x: "--" if pd.isna(x) else f"{100 * x:.1f}"
d1 = lambda x: "--" if pd.isna(x) else (f"+{100 * x:.1f}" if x >= 0 else f"$-${100 * -x:.1f}")


def grouped_rows(fmt, ncol, lang):
    out = []
    for k, (names, lab) in enumerate(GROUPS):
        names = [n for n in names if n in ROWS]
        if not names:
            continue
        if out:
            out.append(r"\midrule")
        out.append(r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (ncol, lab[lang]))
        out += [fmt(n) for n in names]
    return out


def tab_overall(lang):
    H = {"en": r"\textbf{Verifier} & \textbf{AUROC} & \textbf{BAcc} & \textbf{FNR} & \textbf{FPR} & \textbf{Latency (ms)} & \textbf{$E$} \\",
         "zh": r"\textbf{核验器} & \textbf{AUROC} & \textbf{BAcc} & \textbf{FNR} & \textbf{FPR} & \textbf{时延 (ms)} & \textbf{$E$} \\"}[lang]

    sub = o[o.verifier.isin(ROWS)]
    best = {"auroc": sub.auroc.max(), "bacc": sub.bacc.max(), "fnr": sub.fnr.min(), "fpr": sub.fpr.min(),
            "lat": sub.lat.min(), "E": sub.E.max()}
    B = lambda txt, v, m: rf"\textbf{{{txt}}}" if pd.notna(v) and abs(v - best[m]) < 1e-12 else txt

    def fmt(n):
        r = o[o.verifier == n].iloc[0]
        bacc = B(f3(r.bacc), r.bacc, "bacc") + f"\\,{{\\scriptsize[{f3(r.bacc_lo)}, {f3(r.bacc_hi)}]}}"
        E = "--" if pd.isna(r.E) else B(e2(r.E), r.E, "E") + f"\\,{{\\scriptsize[{e2(r.E_lo)}, {e2(r.E_hi)}]}}"
        lat = "--" if pd.isna(r.lat) else B(f"{r.lat:,.0f}", r.lat, "lat")
        return (f"{n} & {B(f3(r.auroc), r.auroc, 'auroc')} & {bacc} & {B(p1(r.fnr), r.fnr, 'fnr')} & "
                f"{B(p1(r.fpr), r.fpr, 'fpr')} & {lat} & {E} \\\\")
    return "\n".join([r"\begin{tabular}{@{}l c l r r r l@{}}", r"\toprule", H, r"\midrule"] + grouped_rows(fmt, 7, lang) +
                     [r"\bottomrule", r"\end{tabular}"])


def tab_gaps(lang):
    panels = [("auroc", r"$\Delta$AUROC", 100), ("bacc", r"$\Delta$BAcc", 100), ("fnr", r"$\Delta$FNR", 100),
              ("fpr", r"$\Delta$FPR", 100), ("E", r"$E$ ratio", 1)]
    H = (r"\textbf{%s} & " % {"en": "Verifier", "zh": "核验器"}[lang]) + " & ".join(rf"\textbf{{{x}}}" for x in GEN[lang]) + r" \\"
    out = [r"\begin{tabular}{@{}l " + "r " * 8 + "@{}}", r"\toprule", H]
    for m, lab, mult in panels:
        out += [r"\midrule", r"\multicolumn{9}{@{}l}{\textbf{%s}} \\" % lab]
        for n in ROWS:
            x = g[g.verifier == n].set_index("genre")
            if x["d_" + m].isna().all():
                continue
            cells = []
            for gg in GENRES:
                v = x.loc[gg, "d_" + m]
                col = g[(g.genre == gg) & g.verifier.isin(ROWS)]["d_" + m].dropna()
                top = col.min() if m in ("fnr", "fpr") else col.max()
                s = "--" if pd.isna(v) else (e1(mult * v) if mult == 100 else e2(v))
                if pd.notna(v) and abs(v - top) < 1e-12:
                    s = rf"\textbf{{{s}}}"
                if x.loc[gg].get("d_" + m + "_sig") is True:
                    s += r"$^{*}$"
                cells.append(s)
            out.append(f"{n} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_length(lang):
    H = (r"\textbf{%s} & " % {"en": "Genre", "zh": "体裁"}[lang]) + " & ".join(rf"\textbf{{{b}}}" for b in BLAB) + r" \\"
    out = [r"\begin{tabular}{@{}l " + "c " * 6 + "@{}}", r"\toprule", H, r"\midrule"]
    means = c.groupby(["genre", "bin"])[["auroc", "bacc"]].mean()
    for gg, lab in zip(GENRES, GFULL[lang]):
        cells = []
        for b in BINS:
            if (gg, b) not in means.index:
                cells.append(""); continue
            col = means.xs(b, level="bin")
            a_, b_ = means.loc[(gg, b), "auroc"], means.loc[(gg, b), "bacc"]
            ta = rf"\textbf{{{f3(a_)}}}" if a_ == col.auroc.max() else f3(a_)
            tb = rf"\textbf{{{f3(b_)}}}" if b_ == col.bacc.max() else f3(b_)
            cells.append(f"{ta} / {tb}")
        out.append(f"{lab} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_rank(lang):
    H1 = {"en": r" & \multicolumn{3}{c}{\textbf{By BAcc}} & \multicolumn{3}{c}{\textbf{By $E$}} \\",
          "zh": r" & \multicolumn{3}{c}{\textbf{按 BAcc}} & \multicolumn{3}{c}{\textbf{按 $E$}} \\"}[lang]
    H2 = {"en": r"\textbf{Genre} & $\tau$ & $\tau$, equal length & Reversals & $\tau$ & $\tau$, equal length & Reversals \\",
          "zh": r"\textbf{体裁} & $\tau$ & $\tau$（相同长度） & 显著反转 & $\tau$ & $\tau$（相同长度） & 显著反转 \\"}[lang]
    out = [r"\begin{tabular}{@{}l r r c r r c@{}}", r"\toprule", H1, r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", H2, r"\midrule"]
    for gg, lab in zip(GENRES, GFULL[lang]):
        cell = []
        for m in ["bacc", "E"]:
            a = rk[(rk.metric == m) & (rk.setting == f"genre:{gg}")].iloc[0]
            b = rk[(rk.metric == m) & (rk.setting == f"length:{gg}")].iloc[0]
            mg = rk[(rk.metric == m) & rk.setting.str.startswith("genre:")].tau.max()
            ml = rk[(rk.metric == m) & rk.setting.str.startswith("length:")].tau.max()
            ta = rf"\textbf{{{a.tau:.2f}}}" if a.tau == mg else f"{a.tau:.2f}"
            tb = rf"\textbf{{{b.tau:.2f}}}" if b.tau == ml else f"{b.tau:.2f}"
            cell += [ta, tb, f"{a.sig_reversals} / {b.sig_reversals}"]
        out.append(f"{lab} & " + " & ".join(cell) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_transfer(lang):
    H = (r"\textbf{%s} & " % {"en": "Verifier", "zh": "核验器"}[lang]) + " & ".join(rf"\textbf{{{x}}}" for x in GEN[lang]) + \
        r" & \textbf{%s} \\" % {"en": "Transfers", "zh": "迁移数"}[lang]
    out = [r"\begin{tabular}{@{}l " + "c " * 8 + r"c@{}}", r"\toprule", H, r"\midrule"]
    for n in ROWS:
        x = t[t.verifier == n].set_index("genre")
        cells = [r"\checkmark" if x.loc[gg, "status"] == "transfer" else r"$\times$" for gg in GENRES]
        k = int((x.status == 'transfer').sum())
        kmax = max(int((t[t.verifier == v].status == "transfer").sum()) for v in ROWS)
        ks = rf"\textbf{{{k}/8}}" if k == kmax else f"{k}/8"
        out.append(f"{n} & " + " & ".join(cells) + f" & {ks} \\\\")
    tot = [str(int((t[t.genre == gg].status == "transfer").sum())) for gg in GENRES]
    out += [r"\midrule", ({"en": "Transfers", "zh": "迁移数"}[lang]) + " & " + " & ".join(tot) +
            f" & {int((t.status == 'transfer').sum())}/{len(t)} \\\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def table(body, cap, label, size=r"\small"):
    return "\n".join([r"\begin{table}[H]", r"\centering", size, r"\setlength{\tabcolsep}{4pt}", body,
                      rf"\caption{{{cap}}}", rf"\label{{{label}}}", r"\end{table}"])


def fig(path, width, cap, label):
    return "\n".join([r"\begin{figure}[H]", r"\centering", rf"\includegraphics[width={width}]{{{path}}}",
                      rf"\caption{{{cap}}}", rf"\label{{{label}}}", r"\end{figure}"])


EN_BODY = r"""% =====================================================================
\section{RQ1: Does Verifier Efficiency Transfer across Genres?}
\label{sec:rq1}

% ---------------------------------------------------------------------
\subsection{Overall performance: quality differs little, cost a lot}
\label{sec:r-overall}

Claude Sonnet 5.5 has the highest BAcc (0.734; Table~\ref{tab:overall}). Among local verifiers FactCG leads (0.698), with AlignScore-large (0.683) and MiniCheck-FT5 (0.680) close behind and overlapping intervals. FactCC (chunked) and SummaC-Conv stay below 0.60 and reject half of the supported targets. Latency ranges from 22~ms per target for ROUGE-L to 3{,}839~ms for InFusE (Figure~\ref{fig:quality-latency}). ROUGE-L is the most efficient ($E = 2.96$, about three times the pool average) because it is the fastest at near-average quality; FactCG ($2.21$) and AlignScore-large ($2.08$) follow and lie on the Pareto frontier with it, while SummaC-Conv and InFusE reach less than a third of the average ($0.30$ and $0.31$).

<<TAB_OVERALL>>

<<FIG_QL>>

\textbf{Finding 1:} \emph{On the natural distribution the local verifiers differ by 11 points of BAcc but by a factor of 173 in latency, and the most accurate local verifier is not the most efficient.}

% ---------------------------------------------------------------------
\subsection{Genre gaps: narrative, papers and dialogue break most verifiers}
\label{sec:r-gaps}

Table~\ref{tab:gaps} gives every verifier's gap in each genre against all other genres. Narrative lowers every local verifier, by 5.5 to 11.8 points of BAcc and 6.7 to 13.1 points of AUROC. In papers the strongest verifiers lose most: FactCG ($-13.3$), Claude Sonnet 5.5 ($-12.3$) and HHEM-2.1-Open ($-11.1$). In dialogue five verifiers fall, HHEM-2.1-Open by 12.1 points, while Claude Sonnet 5.5 rises ($+6.4$). News lowers no verifier, and web lowers three and raises four. Some verifiers fall to chance: SummaC-Conv and ROUGE-L in reports, FactCC (chunked) in interviews, and FactCC (chunked) and ROUGE-L in narrative.

The errors change direction by genre. In web every verifier becomes stricter, rejecting more supported targets (FNR $+6.1$ to $+44.0$ points) and accepting fewer unsupported ones; in narrative most do the same. In papers and reports every verifier becomes more lenient (FPR up by 3.9 to 74.2 points). One threshold tuned on the mixed set therefore errs in opposite directions in different genres. Efficiency moves further than quality because latency follows source length: per target, verifiers take a median 3.5 times as long in reports and 2.8 times in narrative as on the other genres, and 0.13 to 0.15 times as long in web and dialogue, so $E$ drops to a median 0.12 and 0.19 of its value on the other genres in narrative and papers and rises 3.1-fold in web.

<<TAB_GAPS>>

\textbf{Finding 2:} \emph{Quality measured on the other genres does not hold in narrative, papers and dialogue: BAcc falls significantly for 8, 6 and 5 of the 9 verifiers, mostly together with AUROC, so separation itself is lost. No genre is a uniform failure; in narrative only Claude Sonnet 5.5 holds.}

% ---------------------------------------------------------------------
\subsection{Equal length: length explains the narrative gap, not the others}
\label{sec:r-length}

Table~\ref{tab:length} gives AUROC and BAcc averaged over verifiers in each genre and length bin, so each column compares genres at the same length. Papers reach a BAcc of only 0.56 to 0.58 in all three of their bins and are the lowest genre at 1--2K tokens. Long news sources are at chance (AUROC 0.53 and 0.48 at 4--8K and above 8K), while reports of the same length reach 0.70 and 0.75, which is why reports look easier than other genres at equal length. Narrative at 4--8K (AUROC 0.58, BAcc 0.57) lies within the range of the other long genres. Among short sources dialogue (AUROC 0.65) is below news (0.73) and web (0.70), and interviews of 2--4K tokens are also near chance (0.53). Against the other genres in the same bins, BAcc still falls significantly for 4 verifiers in news and dialogue, 3 in papers, interviews, web and narrative, and for none in reports, which rise for 7.

<<TAB_LENGTH>>

\textbf{Finding 3:} \emph{At equal source length most of the narrative gap disappears (median $-8.0$ to $-1.5$ points of BAcc), but papers stay low in every bin and news collapses to chance above 4K tokens.}

% ---------------------------------------------------------------------
\subsection{Rankings: the leaderboard holds in most genres but not in papers and web}
\label{sec:r-rank}

In papers AlignScore-large moves to first and Claude Sonnet 5.5 to third, and FactCG falls significantly below AlignScore-large, MiniCheck-FT5 and InFusE (Table~\ref{tab:rank}, Figure~\ref{fig:rank}). In web HHEM-2.1-Open moves from fifth to second, significantly past AlignScore-large, MiniCheck-FT5 and FactCG. By $E$, ROUGE-L stays first only in web, meetings and interviews; AlignScore-large is first in news, papers and reports, and FactCG in dialogue and narrative. Agreement at equal length is close to that in the genre, so length does not explain the reordering.

<<TAB_RANK>>

<<FIG_RANK>>

\textbf{Finding 4:} \emph{The ranking measured on the mixed benchmark is kept in news, meetings and interviews ($\tau \ge 0.89$) but reordered in papers ($\tau = 0.33$) and web ($\tau = 0.56$, five significant reversals); by $E$, the most efficient verifier overall is first in only three genres.}

% ---------------------------------------------------------------------
\subsection{Answer to RQ1}
\label{sec:r-answer}

Table~\ref{tab:transfer} marks each pair. Of the 26 failures, 20 come with a significant drop in BAcc, 16 with a drop in $E$ and 13 with a verifier falling below one it beats overall; 6 are failures of ranking alone. Failures are most frequent in web (5 verifiers), news and dialogue (4 each). AlignScore-large, InFusE and MiniCheck-FT5 transfer to six genres, Claude Sonnet 5.5 and SummaC-Conv to four. A score on a mixed benchmark therefore predicts neither how well a verifier will do in a given genre nor which verifier to choose there.

<<TAB_TRANSFER>>

\textbf{Finding 5:} \emph{Verifier efficiency does not transfer across genres in general: at equal length it transfers in 46 of 72 verifier--genre pairs (64\%). Every genre except meetings defeats at least three verifiers, no verifier transfers to more than six of the eight genres, and no genre is a uniform failure.}

% =====================================================================
\section{RQ2: Why Does Verifier Efficiency Fail to Transfer?}
\label{sec:r-rq2}

\subsection{Decomposition of the genre gaps}
\subsection{Controlled edits}

% =====================================================================
\section{RQ3: Between Which Genres Does Verifier Efficiency Transfer?}
\label{sec:r-rq3}

\subsection{Transfer matrix}
\subsection{Transfer groups and what decides them}

% =====================================================================
\section{RQ4: Can Existing Verifiers Be Combined to Be Efficient on Every Genre?}
\label{sec:r-rq4}

\subsection{Verifier profiles and complementarity}
\subsection{Realizable combinations}

\end{document}

"""

ZH_BODY = r"""% =====================================================================
\section{RQ1：核验器效率能否跨体裁迁移？}
\label{sec:rq1}

% ---------------------------------------------------------------------
\subsection{总体表现：质量差距小，开销差距大}
\label{sec:r-overall}

Claude Sonnet 5.5 的 BAcc 最高（0.734；表~\ref{tab:overall}）。本地核验器中 FactCG 领先（0.698），AlignScore-large（0.683）和 MiniCheck-FT5（0.680）紧随其后，区间相互重叠。FactCC（分块）和 SummaC-Conv 低于 0.60，拒绝了一半的支持句。时延从 ROUGE-L 的每条 22~ms 到 InFusE 的 3{,}839~ms（图~\ref{fig:quality-latency}）。ROUGE-L 效率最高（$E = 2.96$，约为池平均水平的三倍），因为它最快且质量接近平均；FactCG（$2.21$）和 AlignScore-large（$2.08$）次之，三者都在帕累托前沿上；SummaC-Conv 和 InFusE 不到平均水平的三分之一（$0.30$ 和 $0.31$）。

<<TAB_OVERALL>>

<<FIG_QL>>

\textbf{发现 1：}\emph{在自然分布上，本地核验器的 BAcc 相差 11 个点，时延却相差 173 倍；最准确的本地核验器并不是效率最高的。}

% ---------------------------------------------------------------------
\subsection{体裁差距：叙事、论文和对话使多数核验器失效}
\label{sec:r-gaps}

表~\ref{tab:gaps}~给出每个核验器在每个体裁上相对其他所有体裁的差距。叙事使所有本地核验器下降，BAcc 降 5.5 到 11.8 个点，AUROC 降 6.7 到 13.1 个点。论文上最强的核验器下降最多：FactCG（$-13.3$）、Claude Sonnet 5.5（$-12.3$）和 HHEM-2.1-Open（$-11.1$）。对话上 5 个核验器下降，其中 HHEM-2.1-Open 降了 12.1 个点，而 Claude Sonnet 5.5 上升（$+6.4$）。新闻上没有核验器下降；网页上 3 个下降、4 个上升。有的核验器降到接近随机：报告上的 SummaC-Conv 和 ROUGE-L，访谈上的 FactCC（分块），叙事上的 FactCC（分块）和 ROUGE-L。

错误方向因体裁而异。在网页上所有核验器都变得更严，拒绝更多支持句（FNR 上升 6.1 到 44.0 个点），放过的不支持句更少；叙事上多数核验器也是如此。在论文和报告上所有核验器都变得更松（FPR 上升 3.9 到 74.2 个点）。因此，按混合数据调好的同一个阈值，在不同体裁上会朝相反方向出错。效率的变化比质量更大，因为时延随来源长度变化：与其他体裁相比，核验器每条目标句的时延中位数在报告上是 3.5 倍，在叙事上是 2.8 倍，在网页和对话上只有 0.13 到 0.15 倍；因此 $E$ 在叙事和论文上降到其他体裁上的 0.12 和 0.19 倍（中位数），在网页上升到 3.1 倍。

<<TAB_GAPS>>

\textbf{发现 2：}\emph{在其他体裁上测得的质量，在叙事、论文和对话上不成立：9 个核验器中分别有 8、6 和 5 个 BAcc 显著下降，且大多伴随 AUROC 下降，说明丧失的是区分能力本身。没有统一失效体裁；在叙事上只有 Claude Sonnet 5.5 保持住了。}

% ---------------------------------------------------------------------
\subsection{相同长度：长度解释了叙事的差距，但解释不了其他体裁}
\label{sec:r-length}

表~\ref{tab:length}~给出每个“体裁 $\times$ 长度档”上各核验器的平均 AUROC 和 BAcc，每一列就是在相同长度下比较各体裁。论文在它的三个长度档上 BAcc 都只有 0.56 到 0.58，在 1--2K token 档是最低的体裁。长的新闻来源接近随机（4--8K 和 8K 以上的 AUROC 为 0.53 和 0.48），而同样长度的报告达到 0.70 和 0.75，这就是报告在相同长度下显得更容易的原因。4--8K 的叙事（AUROC 0.58，BAcc 0.57）落在其他长体裁的范围之内。短来源中，对话（AUROC 0.65）低于新闻（0.73）和网页（0.70）；2--4K 的访谈也接近随机（0.53）。与同一长度档内的其他体裁相比，新闻和对话仍有 4 个核验器 BAcc 显著下降，论文、访谈、网页和叙事各 3 个；报告上没有核验器下降，7 个上升。

<<TAB_LENGTH>>

\textbf{发现 3：}\emph{在相同来源长度下，叙事的差距大部分消失（BAcc 中位数从 $-8.0$ 变为 $-1.5$ 个点），但论文在每个长度档都偏低，新闻在 4K token 以上降到接近随机。}

% ---------------------------------------------------------------------
\subsection{排名：排行榜在多数体裁上成立，在论文和网页上不成立}
\label{sec:r-rank}

在论文上，AlignScore-large 升到第一，Claude Sonnet 5.5 降到第三，FactCG 显著落到 AlignScore-large、MiniCheck-FT5 和 InFusE 之后（表~\ref{tab:rank}、图~\ref{fig:rank}）。在网页上，HHEM-2.1-Open 从第五升到第二，显著超过 AlignScore-large、MiniCheck-FT5 和 FactCG。按 $E$ 排名，ROUGE-L 只在网页、会议和访谈上保持第一；AlignScore-large 在新闻、论文和报告上排第一，FactCG 在对话和叙事上排第一。相同长度下的一致程度与体裁上接近，说明排名重排不是长度造成的。

<<TAB_RANK>>

<<FIG_RANK>>

\textbf{发现 4：}\emph{混合基准上测得的排名在新闻、会议和访谈上保持（$\tau \ge 0.89$），在论文（$\tau = 0.33$）和网页（$\tau = 0.56$，5 对显著反转）上被打乱；按 $E$ 排名，总体效率最高的核验器只在三个体裁上排第一。}

% ---------------------------------------------------------------------
\subsection{RQ1 的答案}
\label{sec:r-answer}

表~\ref{tab:transfer}~标出每个组合。26 个失败中，20 个伴随 BAcc 显著下降，16 个伴随 $E$ 显著下降，13 个伴随核验器落到总体上胜过的核验器之后；其中 6 个只是排名失败。失败最多的是网页（5 个核验器），其次是新闻和对话（各 4 个）。AlignScore-large、InFusE 和 MiniCheck-FT5 迁移到 6 个体裁，Claude Sonnet 5.5 和 SummaC-Conv 只迁移到 4 个。因此，混合基准上的分数既不能预测核验器在某个体裁上的表现，也不能决定在该体裁上该选哪个核验器。

<<TAB_TRANSFER>>

\textbf{发现 5：}\emph{核验器效率总体上不能跨体裁迁移：在相同长度下，72 个“核验器—体裁”组合中有 46 个（64\%）迁移成功。除会议外，每个体裁都至少让 3 个核验器迁移失败；没有核验器能迁移到 8 个体裁中的 6 个以上；没有统一失效体裁。}

% =====================================================================
\section{RQ2：核验器效率为什么不能跨体裁迁移？}
\label{sec:r-rq2}

\subsection{体裁差距的分解}
\subsection{控制变量的编辑实验}

% =====================================================================
\section{RQ3：核验器效率在哪些体裁之间可以迁移？}
\label{sec:r-rq3}

\subsection{迁移矩阵}
\subsection{迁移组及其决定因素}

% =====================================================================
\section{RQ4：能否组合现有核验器，使其在每个体裁上都高效？}
\label{sec:r-rq4}

\subsection{核验器画像与互补性}
\subsection{可实现的组合}

\end{document}

"""

CAP = {
 "en": dict(
  overall="Overall performance on the natural distribution (42{,}141 targets), one configuration per method. BAcc and $E$ with 95\\% bootstrap intervals; FNR and FPR in \\%; latency in ms per target; $E = 1$ is the pool average. Bold: best value in each column (highest AUROC, BAcc and $E$; lowest FNR, FPR and latency). Claude Sonnet 5.5 answers yes or no, so it has no AUROC yet, and its API latency is not comparable.",
  ql="BAcc against latency (log scale) for the local verifiers, with 95\\% intervals; the dashed line is the Pareto frontier. The dotted line marks Claude Sonnet 5.5, whose latency is not comparable.",
  gaps="Change of each verifier in each genre against all other genres. AUROC, BAcc, FNR and FPR: difference in points; $E$: ratio of the genre's $E$ to that on the other genres. $^{*}$: the 95\\% interval excludes zero (excludes 1 for the $E$ ratio). Bold: most favourable change in each genre (highest for AUROC, BAcc and $E$; lowest for FNR and FPR). Higher FNR means more supported targets rejected (stricter); higher FPR means more unsupported targets accepted (more lenient).",
  length="AUROC / BAcc in each genre and source-length bin (tokens), averaged over verifiers (AUROC over the verifiers with continuous scores). Only cells with at least 100 targets and 20 of each class are shown. Bold: highest AUROC and BAcc in each length bin.",
  rank="Agreement of each genre's verifier ranking with the natural ranking: Kendall's $\\tau$ in the genre and at equal length, and the number of significantly reversed verifier pairs (in the genre / at equal length). Bold: highest $\\tau$ in each column.",
  rk="Rank of each verifier by BAcc on the natural distribution and in each genre.",
  transfer="Transfer of efficiency at equal length. \\checkmark: neither BAcc nor $E$ falls significantly and the verifier does not fall significantly below a verifier it beats on the natural distribution; $\\times$: otherwise. Claude Sonnet 5.5 is judged on BAcc and ranking only. Bold: most transfers."),
 "zh": dict(
  overall="自然分布上的总体表现（42{,}141 条目标句），每种方法取一个配置。BAcc 和 $E$ 附 95\\% bootstrap 区间；FNR 和 FPR 以 \\% 计；时延为每条目标句的毫秒数；$E = 1$ 为池平均水平。粗体：每列最好的值（AUROC、BAcc 和 $E$ 取最高，FNR、FPR 和时延取最低）。Claude Sonnet 5.5 只回答是或否，因此暂时没有 AUROC，其 API 时延也不可比。",
  ql="本地核验器的 BAcc 与时延（对数刻度），附 95\\% 区间；虚线为帕累托前沿。点线标出 Claude Sonnet 5.5，其时延不可比。",
  gaps="每个核验器在每个体裁上相对其他所有体裁的变化。AUROC、BAcc、FNR 和 FPR 为差值（点）；$E$ 为该体裁上的 $E$ 与其他体裁上的 $E$ 之比。$^{*}$：95\\% 区间不含 0（$E$ 之比的区间不含 1）。粗体：每个体裁中最有利的变化（AUROC、BAcc 和 $E$ 取最高，FNR 和 FPR 取最低）。FNR 升高表示拒绝更多支持句（更严）；FPR 升高表示接受更多不支持句（更松）。",
  length="每个体裁和来源长度档（token）上的 AUROC / BAcc，取各核验器的平均（AUROC 只在输出连续分数的核验器上平均）。只列出至少 100 条、两类各至少 20 条的格子。粗体：每个长度档中最高的 AUROC 和 BAcc。",
  rank="各体裁核验器排名与自然分布排名的一致程度：体裁上和相同长度下的 Kendall $\\tau$，以及显著反转的核验器对数（体裁上 / 相同长度下）。粗体：每列最高的 $\\tau$。",
  rk="每个核验器在自然分布和各体裁上按 BAcc 的名次。",
  transfer="相同长度下的效率迁移。\\checkmark：BAcc 和 $E$ 都没有显著下降，且核验器没有显著落到它在自然分布上胜过的核验器之后；$\\times$：其余情况。Claude Sonnet 5.5 只按 BAcc 和排名判定。粗体：迁移数最多。")}

for lang, path, body in [("en", EN, EN_BODY), ("zh", ZH, ZH_BODY)]:
    cp = CAP[lang]
    rep = {"<<TAB_OVERALL>>": table(tab_overall(lang), cp["overall"], "tab:overall"),
           "<<FIG_QL>>": fig("figures/rq1_quality_latency.pdf", "0.62\\linewidth", cp["ql"], "fig:quality-latency"),
           "<<TAB_GAPS>>": table(tab_gaps(lang), cp["gaps"], "tab:gaps", r"\footnotesize"),
           "<<TAB_LENGTH>>": table(tab_length(lang), cp["length"], "tab:length"),
           "<<TAB_RANK>>": table(tab_rank(lang), cp["rank"], "tab:rank"),
           "<<FIG_RANK>>": fig("figures/rq1_rank_changes.pdf", "\\linewidth", cp["rk"], "fig:rank"),
           "<<TAB_TRANSFER>>": table(tab_transfer(lang), cp["transfer"], "tab:transfer")}
    for k, v in rep.items():
        body = body.replace(k, v)
    src = open(path).read()
    a = src.index("% =====================================================================\n\\section{")
    open(path, "w").write(src[:a] + body)
print("built")

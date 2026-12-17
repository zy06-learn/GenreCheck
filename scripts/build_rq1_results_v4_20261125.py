"""Build the RQ1 part of Benchmark Results (EN and ZH) from the v4 analysis outputs. Usage: build_results.py V4 EN_TEX ZH_TEX"""
import sys
import pandas as pd

V4, EN, ZH = sys.argv[1:4]
o = pd.read_csv(f"{V4}/overall.csv"); g = pd.read_csv(f"{V4}/genre_gaps.csv"); s = pd.read_csv(f"{V4}/genre_summary.csv")
L = pd.read_csv(f"{V4}/length_gaps.csv"); rk = pd.read_csv(f"{V4}/rankings.csv"); t = pd.read_csv(f"{V4}/transfer.csv")
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GEN = {"en": ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"],
       "zh": ["新闻", "论文", "报告", "网页", "会议", "访谈", "对话", "叙事"]}
GSH = {"en": ["News", "Pap.", "Rep.", "Web", "Meet.", "Int.", "Dial.", "Narr."], "zh": GEN["zh"]}
f3 = lambda x: "--" if pd.isna(x) else (f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else "$-$" + f"{-x:.3f}".replace("0.", ".", 1))
e2 = lambda x: "--" if pd.isna(x) else (f"+{x:.2f}" if x >= 0 else f"$-${-x:.2f}")
p1 = lambda x: "--" if pd.isna(x) else f"{100 * x:.1f}"
d1 = lambda x: "--" if pd.isna(x) else (f"+{100 * x:.1f}" if x >= 0 else f"$-${100 * -x:.1f}")
FT = ["SummaC-ZS", "SummaC-Conv", "InFusE", "AlignScore-base", "AlignScore-large", "MiniCheck-RoBERTa",
      "MiniCheck-DeBERTa", "MiniCheck-FT5", "FactCG", "FactCC", "FactCC, chunked", "HHEM-2.1-Open", "HHEM-1.0-Open"]
GROUPS = [(FT, {"en": "Fine-tuned checkers", "zh": "微调核验器"}),
          (["Claude Sonnet 5.5"], {"en": "Prompted LLM judges", "zh": "提示式 LLM 判断器"}),
          (["ROUGE-L"], {"en": "Lexical baseline", "zh": "词汇基线"})]


def tab_overall(lang):
    H = {"en": r"\textbf{Verifier} & \textbf{AUROC} & \textbf{BAcc} & \textbf{FNR} & \textbf{FPR} & \textbf{Latency (ms)} & \textbf{$E$} \\",
         "zh": r"\textbf{核验器} & \textbf{AUROC} & \textbf{BAcc} & \textbf{FNR} & \textbf{FPR} & \textbf{时延 (ms)} & \textbf{$E$} \\"}[lang]
    out = [r"\begin{tabular}{@{}l c l r r r l@{}}", r"\toprule", H, r"\midrule"]
    for k, (names, lab) in enumerate(GROUPS):
        if k:
            out.append(r"\midrule")
        out.append(r"\multicolumn{7}{@{}l}{\emph{%s}} \\" % lab[lang])
        for n in names:
            r = o[o.verifier == n].iloc[0]
            bacc = f"{f3(r.bacc)}\\,{{\\scriptsize[{f3(r.bacc_lo)}, {f3(r.bacc_hi)}]}}"
            E = "--" if pd.isna(r.E) else f"{e2(r.E)}\\,{{\\scriptsize[{e2(r.E_lo)}, {e2(r.E_hi)}]}}"
            lat = "--" if pd.isna(r.lat) else f"{r.lat:,.0f}"
            out.append(f"{n} & {f3(r.auroc)} & {bacc} & {p1(r.fnr)} & {p1(r.fpr)} & {lat} & {E} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_genre(lang):
    H = {"en": r"\textbf{Genre} & \textbf{BAcc$\downarrow$} & \textbf{AUROC$\downarrow$} & \textbf{$\Delta$AUROC} & \textbf{$\Delta$BAcc} & \textbf{$\Delta$FNR} & \textbf{$\Delta$FPR} & \textbf{Latency} & \textbf{$\Delta E$} & \textbf{At chance} \\",
         "zh": r"\textbf{体裁} & \textbf{BAcc$\downarrow$} & \textbf{AUROC$\downarrow$} & \textbf{$\Delta$AUROC} & \textbf{$\Delta$BAcc} & \textbf{$\Delta$FNR} & \textbf{$\Delta$FPR} & \textbf{时延} & \textbf{$\Delta E$} & \textbf{接近随机} \\"}[lang]
    out = [r"\begin{tabular}{@{}l c c r r r r r r c@{}}", r"\toprule", H, r"\midrule"]
    for gg, lab in zip(GENRES, GEN[lang]):
        r = s[s.genre == gg].iloc[0]
        out.append(f"{lab} & {r.bacc_lower}/{r.n_verifiers} & {r.auroc_lower}/{r.auroc_n} & {d1(r.median_d_auroc)} & "
                   f"{d1(r.median_d_bacc)} & {d1(r.median_d_fnr)} & {d1(r.median_d_fpr)} & "
                   f"{r.median_lat_ratio:.2f}$\\times$ & {e2(r.median_d_E)} & {r.at_chance} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_length(lang):
    H = {"en": r"\textbf{Genre} & \textbf{Length bins compared} & \textbf{$\Delta$BAcc, all lengths} & \textbf{$\Delta$BAcc, equal length} & \textbf{Lower / higher} & \textbf{$\Delta$AUROC} & \textbf{$\Delta E$} \\",
         "zh": r"\textbf{体裁} & \textbf{参与比较的长度档} & \textbf{$\Delta$BAcc（全部长度）} & \textbf{$\Delta$BAcc（相同长度）} & \textbf{下降 / 上升} & \textbf{$\Delta$AUROC} & \textbf{$\Delta E$} \\"}[lang]
    out = [r"\begin{tabular}{@{}l l r r c r r@{}}", r"\toprule", H, r"\midrule"]
    for gg, lab in zip(GENRES, GEN[lang]):
        x = L[L.genre == gg]
        low = int(((x.d_bacc < 0) & (x.d_bacc_sig == True)).sum()); hi = int(((x.d_bacc > 0) & (x.d_bacc_sig == True)).sum())
        bins = x.bins.iloc[0].replace("<=", r"$\le$").replace(">", r"$>$").replace(" ", ", ")
        raw = s[s.genre == gg].iloc[0].median_d_bacc
        out.append(f"{lab} & {bins} & {d1(raw)} & {d1(x.d_bacc.median())} & {low} / {hi} & {d1(x.d_auroc.median())} & {e2(x.d_E.median())} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_rank(lang):
    H1 = {"en": r" & \multicolumn{3}{c}{\textbf{By BAcc}} & \multicolumn{3}{c}{\textbf{By $E$}} \\",
          "zh": r" & \multicolumn{3}{c}{\textbf{按 BAcc}} & \multicolumn{3}{c}{\textbf{按 $E$}} \\"}[lang]
    H2 = {"en": r"\textbf{Genre} & $\tau$ & $\tau$, equal length & Reversals & $\tau$ & $\tau$, equal length & Reversals \\",
          "zh": r"\textbf{体裁} & $\tau$ & $\tau$（相同长度） & 显著反转 & $\tau$ & $\tau$（相同长度） & 显著反转 \\"}[lang]
    out = [r"\begin{tabular}{@{}l r r c r r c@{}}", r"\toprule", H1, r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", H2, r"\midrule"]
    for gg, lab in zip(GENRES, GEN[lang]):
        cell = []
        for m in ["bacc", "E"]:
            a = rk[(rk.metric == m) & (rk.setting == f"genre:{gg}")].iloc[0]
            b = rk[(rk.metric == m) & (rk.setting == f"length:{gg}")].iloc[0]
            cell += [f"{a.tau:.2f}", f"{b.tau:.2f}", f"{a.sig_reversals} / {b.sig_reversals}"]
        out.append(f"{lab} & " + " & ".join(cell) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_transfer(lang):
    H = {"en": r"\textbf{Verifier} & " + " & ".join(rf"\textbf{{{x}}}" for x in GSH["en"]) + r" & \textbf{Transfers} \\",
         "zh": r"\textbf{核验器} & " + " & ".join(rf"\textbf{{{x}}}" for x in GSH["zh"]) + r" & \textbf{迁移数} \\"}[lang]
    out = [r"\begin{tabular}{@{}l " + "c " * 8 + r"c@{}}", r"\toprule", H, r"\midrule"]
    for names, _ in GROUPS:
        for n in names:
            x = t[t.verifier == n].set_index("genre")
            cells = [r"\checkmark" if x.loc[gg, "status"] == "transfer" else r"$\times$" for gg in GENRES]
            out.append(f"{n} & " + " & ".join(cells) + f" & {int((x.status == 'transfer').sum())}/8 \\\\")
    tot = [str(int((t[t.genre == gg].status == "transfer").sum())) for gg in GENRES]
    lab = {"en": "Transfers", "zh": "迁移数"}[lang]
    out += [r"\midrule", f"{lab} & " + " & ".join(tot) + f" & {int((t.status == 'transfer').sum())}/{len(t)} \\\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def fig(path, width, cap, label):
    return "\n".join([r"\begin{figure}[!tbp]", r"\centering", rf"\includegraphics[width={width}]{{{path}}}",
                      rf"\caption{{{cap}}}", rf"\label{{{label}}}", r"\end{figure}"])


def table(body, cap, label, size=r"\small"):
    return "\n".join([r"\begin{table}[!tbp]", r"\centering", size, r"\setlength{\tabcolsep}{4pt}", body,
                      rf"\caption{{{cap}}}", rf"\label{{{label}}}", r"\end{table}"])


T = {}
for lang in ["en", "zh"]:
    T[lang] = dict(overall=tab_overall(lang), genre=tab_genre(lang), length=tab_length(lang), rank=tab_rank(lang),
                   transfer=tab_transfer(lang))

EN_BODY = r"""% =====================================================================
\section{Analysis Set and Coverage}
\label{sec:r0}

The analysis set has 42{,}141 targets, 6{,}254 of them unsupported. This version covers the 15 verifiers that have scored every target: 13 fine-tuned checkers, the lexical baseline and the Claude Sonnet 5.5 reference. The Qwen judges and Bespoke-MiniCheck-7B are still running and will be added to the same tables; until then the constants of $E$ are provisional. HHEM-2.1-Open has no score for 628 targets on the longest news and report sources (coverage 98.5\%; 87.5\% in reports); its BAcc is 0.646 on scored targets and 0.636 with failures counted as wrong. Claude Sonnet 5.5 has one unparsed reply. Claude's latency is not comparable, so it has no latency and no $E$.

% =====================================================================
\section{RQ1: Does Verifier Efficiency Transfer across Genres?}
\label{sec:rq1}

% ---------------------------------------------------------------------
\subsection{The mixed benchmark separates quality little and cost a lot}
\label{sec:r-overall}

\textbf{Finding 1:} \emph{On the natural distribution the local verifiers differ by at most 14 points of BAcc but by a factor of 175 in latency, and the most accurate verifier is not the most efficient.}

Table~\ref{tab:overall} and Figure~\ref{fig:quality-latency} give the reference values. Claude Sonnet 5.5 has the highest BAcc (0.734). Among local verifiers FactCG leads (0.698), and its interval overlaps those of AlignScore-large (0.683) and MiniCheck-FT5 (0.680). SummaC-ZS and FactCC stay below 0.58, rejecting about 65\% of supported targets. Latency ranges from 22~ms per target for ROUGE-L to 3{,}839~ms for InFusE. ROUGE-L ($E = +1.44$) and HHEM-1.0-Open ($+1.41$) are the most efficient because they are among the fastest at near-average quality; among accurate verifiers AlignScore-base ($+1.05$) and FactCG ($+0.94$) lead.

<<TAB_OVERALL>>

<<FIG_QL>>

% ---------------------------------------------------------------------
\subsection{Papers, dialogue and narrative break most verifiers; no genre breaks all}
\label{sec:r-gaps}

\textbf{Finding 2:} \emph{Quality measured on the other genres does not hold in papers, dialogue and narrative: BAcc falls significantly for 10, 10 and 14 of the 15 verifiers, and AUROC falls for most of them, so the verifiers lose the ability to separate the two classes, not only the right threshold. No genre is a uniform failure: in narrative only Claude Sonnet 5.5 holds.}

Figure~\ref{fig:genre-gaps} shows every verifier's gap in BAcc and $E$, and Table~\ref{tab:genre} summarizes each genre. Narrative has the largest median gaps ($-8.0$ points of BAcc, $-9.4$ of AUROC), followed by papers ($-6.8$, $-6.2$) and dialogue ($-3.5$, $-3.3$). News shows no significant drop, and web and reports lower only three and two verifiers while raising others. Some verifiers fall to chance: SummaC-Conv and ROUGE-L in reports, both FactCC variants in interviews, and SummaC-ZS, both FactCC variants and ROUGE-L in narrative.

The errors change direction by genre (Figure~\ref{fig:error-direction}). In web and narrative verifiers become too strict: they reject more supported targets (median FNR $+24.4$ and $+25.1$ points) and let fewer unsupported ones through. In papers and reports they become too lenient (FPR $+32.6$ and $+14.0$ points). One threshold tuned on the mixed set therefore errs in opposite directions in different genres.

Efficiency moves further than quality, because latency follows source length. Verifiers take 3.5 times as long per target in reports and 2.7 times in narrative as on the other genres, and 0.16 to 0.18 times as long in web and dialogue. The median $\Delta E$ is $-2.65$ in narrative and $-2.04$ in papers, and $+1.36$ in web.

<<FIG_GAPS>>

<<TAB_GENRE>>

<<FIG_ERR>>

% ---------------------------------------------------------------------
\subsection{Length explains part of the gaps, not all}
\label{sec:r-length}

\textbf{Finding 3:} \emph{At equal source length the narrative gap shrinks from $-8.0$ to $-3.4$ points, but papers ($-4.0$), dialogue ($-2.5$) and news ($-3.1$) remain below the other genres, and reports turn out easier than news and papers of the same length ($+12.2$).}

Table~\ref{tab:length} and Figure~\ref{fig:length} compare each genre with the other genres in the same length bins. Long sources explain much of the narrative gap: more than half of it disappears when narrative is compared with other genres of the same length. Dialogue still loses for 8 of 15 verifiers at equal length, papers for 5 and narrative for 7. News, which looked unproblematic overall, falls behind other genres of the same length, with 6 verifiers significantly lower. The comparisons are limited by the data: web and dialogue can be compared only below 512 tokens, and narrative only in two bins.

<<TAB_LENGTH>>

<<FIG_LEN>>

% ---------------------------------------------------------------------
\subsection{The leaderboard order holds in some genres and reverses in others}
\label{sec:r-rank}

\textbf{Finding 4:} \emph{The verifier ranking measured on the mixed benchmark is reordered significantly in web and papers, where the natural order of 12 and 7 verifier pairs reverses; by $E$, the most efficient verifier overall stays first in only two genres.}

Table~\ref{tab:rank} gives Kendall's $\tau$ between each genre's ranking and the natural one, and Figure~\ref{fig:rank} the ranks by BAcc. Agreement is high in news, meetings and interviews ($\tau \ge 0.89$) and lowest in papers ($\tau = 0.43$), where AlignScore-large moves to first and Claude Sonnet 5.5 to third. In web HHEM-2.1-Open significantly overtakes six verifiers that beat it overall. By $E$, ROUGE-L, first overall, stays first only in web and meetings and falls to eleventh in reports; HHEM-1.0-Open is first in five genres. At equal length the agreement is generally lower (news 0.90 to 0.73), and the genres with most reversals stay the same (web 12, reports 8, papers 7).

<<TAB_RANK>>

<<FIG_RANK>>

% ---------------------------------------------------------------------
\subsection{Answer to RQ1}
\label{sec:r-answer}

\textbf{Finding 5:} \emph{Verifier efficiency does not transfer across genres in general: at equal length it transfers in 63 of 120 verifier--genre pairs (53\%). Failures concentrate in web, news, dialogue and papers; no verifier transfers to every genre, and no genre is a uniform failure.}

Table~\ref{tab:transfer} marks each verifier--genre pair. Of the 57 failures, 33 come with a significant drop in BAcc, 28 with a drop in $E$, and 36 with a verifier falling below one it beats overall; 23 are failures of ranking alone. Web fails for 12 verifiers almost entirely through reordering, while dialogue, papers and narrative fail mostly through lost quality. AlignScore-large transfers most often (6 of 8 genres) and SummaC-Conv least (1 of 8). A score on a mixed benchmark therefore predicts neither how well a verifier will do in a given genre nor which verifier to choose there.

<<TAB_TRANSFER>>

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
\section{分析集与覆盖率}
\label{sec:r0}

分析集共 42{,}141 条目标句，其中 6{,}254 条不受支持。本版本包括已对全部目标句打分的 15 个核验器：13 个微调核验器、词汇基线和 Claude Sonnet 5.5 参照。Qwen 判断器和 Bespoke-MiniCheck-7B 仍在运行，跑完后加入同样的表格；在此之前 $E$ 的标准化常数是暂定的。HHEM-2.1-Open 在最长的新闻和报告来源上有 628 条没有分数（覆盖率 98.5\%，报告上为 87.5\%）；它在有分数的目标句上 BAcc 为 0.646，把失败计为错误时为 0.636。Claude Sonnet 5.5 有 1 条回复无法解析。Claude 的时延不可比，因此不报时延和 $E$。

% =====================================================================
\section{RQ1：核验器效率能否跨体裁迁移？}
\label{sec:rq1}

% ---------------------------------------------------------------------
\subsection{混合基准上质量差距小、开销差距大}
\label{sec:r-overall}

\textbf{发现 1：}\emph{在自然分布上，本地核验器的 BAcc 最多相差 14 个点，时延却相差 175 倍；最准确的核验器并不是效率最高的。}

表~\ref{tab:overall}~和图~\ref{fig:quality-latency}~给出参照值。Claude Sonnet 5.5 的 BAcc 最高（0.734）。本地核验器中 FactCG 领先（0.698），其区间与 AlignScore-large（0.683）和 MiniCheck-FT5（0.680）重叠。SummaC-ZS 和 FactCC 低于 0.58，约 65\% 的支持句被它们拒绝。时延从 ROUGE-L 的每条 22~ms 到 InFusE 的 3{,}839~ms。ROUGE-L（$E = +1.44$）和 HHEM-1.0-Open（$+1.41$）效率最高，因为它们属于最快的一批且质量接近平均；在准确的核验器中，AlignScore-base（$+1.05$）和 FactCG（$+0.94$）领先。

<<TAB_OVERALL>>

<<FIG_QL>>

% ---------------------------------------------------------------------
\subsection{论文、对话和叙事使多数核验器失效，但没有体裁使全部失效}
\label{sec:r-gaps}

\textbf{发现 2：}\emph{在其他体裁上测得的质量，在论文、对话和叙事上不成立：15 个核验器中分别有 10、10 和 14 个 BAcc 显著下降，其中多数 AUROC 也下降，说明核验器丧失的是区分两类的能力，而不只是合适的阈值。没有统一失效体裁：在叙事上只有 Claude Sonnet 5.5 保持住了。}

图~\ref{fig:genre-gaps}~给出每个核验器在 BAcc 和 $E$ 上的差距，表~\ref{tab:genre}~汇总每个体裁。叙事的差距中位数最大（BAcc $-8.0$ 个点，AUROC $-9.4$），其次是论文（$-6.8$、$-6.2$）和对话（$-3.5$、$-3.3$）。新闻没有显著下降；网页和报告上分别只有 3 个和 2 个核验器下降，另有核验器上升。有的核验器降到接近随机：报告上的 SummaC-Conv 和 ROUGE-L，访谈上的两个 FactCC，叙事上的 SummaC-ZS、两个 FactCC 和 ROUGE-L。

错误方向因体裁而异（图~\ref{fig:error-direction}）。在网页和叙事上核验器变得过严：拒绝更多支持句（FNR 中位数 $+24.4$ 和 $+25.1$ 个点），放过的不支持句更少。在论文和报告上则变得过松（FPR $+32.6$ 和 $+14.0$ 个点）。因此，按混合数据调好的同一个阈值，在不同体裁上会朝相反方向出错。

效率的变化比质量更大，因为时延随来源长度变化。与其他体裁相比，核验器在报告上每条要花 3.5 倍时间，在叙事上 2.7 倍，在网页和对话上只要 0.16 到 0.18 倍。$\Delta E$ 中位数在叙事上为 $-2.65$，论文上为 $-2.04$，网页上为 $+1.36$。

<<FIG_GAPS>>

<<TAB_GENRE>>

<<FIG_ERR>>

% ---------------------------------------------------------------------
\subsection{长度只能解释一部分差距}
\label{sec:r-length}

\textbf{发现 3：}\emph{在相同来源长度下，叙事的差距从 $-8.0$ 缩小到 $-3.4$ 个点；但论文（$-4.0$）、对话（$-2.5$）和新闻（$-3.1$）仍低于其他体裁，而报告比同样长度的新闻和论文更容易（$+12.2$）。}

表~\ref{tab:length}~和图~\ref{fig:length}~把每个体裁与同一长度档内的其他体裁比较。长来源解释了叙事差距的大部分：与同样长度的其他体裁相比，叙事的差距少了一半以上。在相同长度下，对话仍有 15 个核验器中的 8 个显著下降，论文 5 个，叙事 7 个。新闻在总体上看似没有问题，但与同样长度的其他体裁相比就落在后面，有 6 个核验器显著下降。这些比较受数据限制：网页和对话只能在 512 token 以下比较，叙事只在两个长度档中出现。

<<TAB_LENGTH>>

<<FIG_LEN>>

% ---------------------------------------------------------------------
\subsection{排行榜的顺序在一些体裁上成立，在另一些体裁上反转}
\label{sec:r-rank}

\textbf{发现 4：}\emph{在混合基准上测得的核验器排名，在网页和论文上被显著打乱，分别有 12 对和 7 对核验器的自然先后关系反转；按 $E$ 排名，总体效率最高的核验器只在两个体裁上保持第一。}

表~\ref{tab:rank}~给出每个体裁排名与自然分布排名之间的 Kendall $\tau$，图~\ref{fig:rank}~给出按 BAcc 的名次。新闻、会议和访谈上一致程度高（$\tau \ge 0.89$），论文上最低（$\tau = 0.43$）：AlignScore-large 升到第一，Claude Sonnet 5.5 降到第三。在网页上，HHEM-2.1-Open 显著超过了六个在总体上胜过它的核验器。按 $E$ 排名，总体第一的 ROUGE-L 只在网页和会议上保持第一，在报告上降到第十一；HHEM-1.0-Open 在五个体裁上排第一。在相同长度下，一致程度普遍更低（新闻从 0.90 降到 0.73），反转最多的体裁不变（网页 12 对、报告 8 对、论文 7 对）。

<<TAB_RANK>>

<<FIG_RANK>>

% ---------------------------------------------------------------------
\subsection{RQ1 的答案}
\label{sec:r-answer}

\textbf{发现 5：}\emph{核验器效率总体上不能跨体裁迁移：在相同长度下，120 个“核验器—体裁”组合中只有 63 个（53\%）迁移成功。失败集中在网页、新闻、对话和论文；没有核验器能迁移到所有体裁，也没有统一失效体裁。}

表~\ref{tab:transfer}~标出每个“核验器—体裁”组合。57 个失败中，33 个伴随 BAcc 显著下降，28 个伴随 $E$ 显著下降，36 个伴随核验器落到总体上胜过的核验器之后；其中 23 个只是排名失败。网页上 12 个核验器失败，几乎全部来自排名重排；对话、论文和叙事上的失败则主要来自质量下降。AlignScore-large 迁移成功最多（8 个体裁中 6 个），SummaC-Conv 最少（1 个）。因此，混合基准上的分数既不能预测核验器在某个体裁上的表现，也不能决定在该体裁上该选哪个核验器。

<<TAB_TRANSFER>>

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
  overall="Overall performance on the natural distribution (42{,}141 targets). BAcc and $E$ with 95\\% bootstrap intervals. FNR: supported targets judged unsupported (\\%). FPR: unsupported targets judged supported (\\%). Latency: mean milliseconds per target. $E = z(\\text{BAcc}) - z(\\log_{10} L)$ over the local verifiers; higher is better, 0 is the pool average.",
  ql="Quality against latency on the natural distribution, with 95\\% intervals of BAcc. Latency is on a log scale.",
  gaps="Genre gaps of every verifier: the value in the genre minus the value on all other genres, for BAcc (left, points) and $E$ (right). Bold: the 95\\% interval excludes zero.",
  genre="Genre gaps summarized over verifiers. BAcc$\\downarrow$ and AUROC$\\downarrow$: verifiers whose value falls significantly. $\\Delta$ columns: median gap over verifiers (points for AUROC, BAcc, FNR and FPR). Latency: median ratio to the other genres. At chance: verifiers whose BAcc interval in the genre includes 0.5.",
  err="Direction of the errors: change in FNR against change in FPR for every verifier--genre pair. Right of zero: more supported targets rejected (too strict); above zero: more unsupported targets accepted (too lenient).",
  length="Genre gaps at equal source length. Each genre is compared with the equal-weight mean of the other genres in the same length bins. Median over verifiers; Lower / higher: verifiers with a significant drop or rise in BAcc at equal length.",
  len="Median BAcc gap over verifiers on all lengths and at equal length; bars show the interquartile range over verifiers.",
  rank="Agreement of each genre's verifier ranking with the natural ranking: Kendall's $\\tau$ in the genre and at equal length, and the number of significantly reversed verifier pairs (in the genre / at equal length).",
  rk="Rank of every verifier by BAcc on the natural distribution and in each genre.",
  transfer="Transfer of efficiency at equal length. \\checkmark: neither BAcc nor $E$ falls significantly and the verifier does not fall significantly below a verifier it beats on the natural distribution; $\\times$: otherwise. Claude Sonnet 5.5 is judged on BAcc and ranking only."),
 "zh": dict(
  overall="自然分布上的总体表现（42{,}141 条目标句）。BAcc 和 $E$ 附 95\\% bootstrap 区间。FNR：支持句被判为不支持的比例（\\%）。FPR：不支持句被判为支持的比例（\\%）。时延：每条目标句的平均毫秒数。$E = z(\\text{BAcc}) - z(\\log_{10} L)$，在本地核验器上标准化；越高越好，0 为池平均水平。",
  ql="自然分布上的质量与时延，BAcc 附 95\\% 区间。时延取对数刻度。",
  gaps="每个核验器的体裁差距：该体裁上的值减去其他所有体裁上的值，左为 BAcc（点），右为 $E$。粗体：95\\% 区间不含 0。",
  genre="按体裁汇总的差距。BAcc$\\downarrow$ 和 AUROC$\\downarrow$：该值显著下降的核验器数。$\\Delta$ 列：各核验器差距的中位数（AUROC、BAcc、FNR、FPR 以点计）。时延：与其他体裁之比的中位数。接近随机：在该体裁上 BAcc 区间包含 0.5 的核验器数。",
  err="错误方向：每个“核验器—体裁”组合的 FNR 变化对 FPR 变化。0 的右侧：拒绝更多支持句（过严）；0 的上方：接受更多不支持句（过松）。",
  length="相同来源长度下的体裁差距。每个体裁与同一长度档内其他体裁的等权平均比较。取各核验器的中位数；下降 / 上升：相同长度下 BAcc 显著下降或上升的核验器数。",
  len="各核验器 BAcc 差距的中位数，分别在全部长度和相同长度下；误差线为各核验器的四分位距。",
  rank="各体裁核验器排名与自然分布排名的一致程度：体裁上和相同长度下的 Kendall $\\tau$，以及显著反转的核验器对数（体裁上 / 相同长度下）。",
  rk="每个核验器在自然分布和各体裁上按 BAcc 的名次。",
  transfer="相同长度下的效率迁移。\\checkmark：BAcc 和 $E$ 都没有显著下降，且核验器没有显著落到它在自然分布上胜过的核验器之后；$\\times$：其余情况。Claude Sonnet 5.5 只按 BAcc 和排名判定。")}

for lang, path, body in [("en", EN, EN_BODY), ("zh", ZH, ZH_BODY)]:
    c = CAP[lang]
    rep = {
     "<<TAB_OVERALL>>": table(T[lang]["overall"], c["overall"], "tab:overall"),
     "<<FIG_QL>>": fig("figures/rq1_quality_latency.pdf", "0.62\\linewidth", c["ql"], "fig:quality-latency"),
     "<<FIG_GAPS>>": fig("figures/rq1_genre_gaps.pdf", "\\linewidth", c["gaps"], "fig:genre-gaps"),
     "<<TAB_GENRE>>": table(T[lang]["genre"], c["genre"], "tab:genre", r"\footnotesize"),
     "<<FIG_ERR>>": fig("figures/rq1_error_direction.pdf", "0.6\\linewidth", c["err"], "fig:error-direction"),
     "<<TAB_LENGTH>>": table(T[lang]["length"], c["length"], "tab:length", r"\scriptsize"),
     "<<FIG_LEN>>": fig("figures/rq1_length_control.pdf", "0.6\\linewidth", c["len"], "fig:length"),
     "<<TAB_RANK>>": table(T[lang]["rank"], c["rank"], "tab:rank"),
     "<<FIG_RANK>>": fig("figures/rq1_rank_changes.pdf", "\\linewidth", c["rk"], "fig:rank"),
     "<<TAB_TRANSFER>>": table(T[lang]["transfer"], c["transfer"], "tab:transfer"),
    }
    for k, v in rep.items():
        body = body.replace(k, v)
    src = open(path).read()
    a = src.index("% =====================================================================\n\\section{")
    out = src[:a] + body
    if "graphicx" not in out[:a]:
        out = out.replace("\\usepackage{booktabs", "\\usepackage{graphicx}\n\\usepackage{booktabs", 1)
    if "flafter" not in out[:a]:
        out = out.replace("\\begin{document}", "\\usepackage{flafter}\n\\begin{document}", 1)
    open(path, "w").write(out)
print("built")

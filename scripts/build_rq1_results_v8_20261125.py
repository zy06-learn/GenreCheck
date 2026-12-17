"""Build the RQ1 part of Benchmark Results (EN and ZH) from the v7 analysis. Usage: build_rq1_results_v8.py V7 EN_TEX ZH_TEX
v8: adds the task split, equal-length error and efficiency panels, equal-length ranks and a coverage appendix.
v7: values first and gaps second in the genre table; captions and section text cut to what the tables do not show;
all findings and the answer to RQ1 at the end; no transfer counts or rank-correlation table."""
import sys
import pandas as pd

V, EN, ZH = sys.argv[1:4]
REN = {"FactCC, chunked": "FactCC"}
o = pd.read_csv(f"{V}/overall.csv"); g = pd.read_csv(f"{V}/genre_gaps.csv"); c = pd.read_csv(f"{V}/length_cells.csv")
L = pd.read_csv(f"{V}/length_gaps.csv"); tk = pd.read_csv(f"{V}/task.csv"); tw = pd.read_csv(f"{V}/task_within.csv")
gs = pd.read_csv(f"{V}/genre_gaps_summ.csv")
import numpy as np
for x in (o, g, c, L, tk, tw, gs):
    x["verifier"] = x["verifier"].replace(REN)
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GEN = {"en": ["News", "Papers", "Reports", "Web", "Meet.", "Interv.", "Dial.", "Narr."],
       "zh": ["新闻", "论文", "报告", "网页", "会议", "访谈", "对话", "叙事"]}
GFULL = {"en": ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"], "zh": GEN["zh"]}
BINS = ["<=512", "512-1K", "1-2K", "2-4K", "4-8K", ">8K"]
BLAB = [r"$\le$512", "0.5--1K", "1--2K", "2--4K", "4--8K", r"$>$8K"]
FT = ["SummaC-Conv", "InFusE", "AlignScore-large", "MiniCheck-FT5", "Bespoke-MiniCheck-7B", "FactCG", "FactCC", "HHEM-2.1-Open"]
GROUPS = [(FT, {"en": "Fine-tuned checkers", "zh": "微调核验器"}),
          (["Qwen3.8-27B", "Claude Sonnet 5.5"], {"en": "Prompted LLM judges", "zh": "提示式 LLM 判断器"}),
          (["ROUGE-L"], {"en": "Lexical baseline", "zh": "词汇基线"})]
ROWS = [n for names, _ in GROUPS for n in names if n in set(o.verifier)]
f3 = lambda x: "--" if pd.isna(x) else (f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else "$-$" + f"{-x:.3f}".replace("0.", ".", 1))
e2 = lambda x: "--" if pd.isna(x) else f"{x:.2f}"
p1 = lambda x: "--" if pd.isna(x) else f"{100 * x:.1f}"
s1 = lambda x: (f"+{x:.1f}" if x >= 0 else f"$-${-x:.1f}")
bold = lambda t: rf"\textbf{{{t}}}"


def tab_overall(lang):
    H = {"en": r"\textbf{Verifier} & \textbf{AUROC} & \textbf{BAcc} & \textbf{FNR} & \textbf{FPR} & \textbf{Latency (ms)} & \textbf{$E$} \\",
         "zh": r"\textbf{核验器} & \textbf{AUROC} & \textbf{BAcc} & \textbf{FNR} & \textbf{FPR} & \textbf{时延 (ms)} & \textbf{$E$} \\"}[lang]
    sub = o[o.verifier.isin(ROWS)]
    best = {"auroc": sub.auroc.max(), "bacc": sub.bacc.max(), "fnr": sub.fnr.min(), "fpr": sub.fpr.min(),
            "lat": sub.lat.min(), "E": sub.E.max()}
    B = lambda t, v, m: bold(t) if pd.notna(v) and abs(v - best[m]) < 1e-12 else t
    out = [r"\begin{tabular}{@{}l c l r r r l@{}}", r"\toprule", H]
    for names, lab in GROUPS:
        names = [n for n in names if n in ROWS]
        if not names:
            continue
        out += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{%s}} \\" % lab[lang]]
        for n in names:
            r = o[o.verifier == n].iloc[0]
            bacc = B(f3(r.bacc), r.bacc, "bacc") + f"\\,{{\\scriptsize[{f3(r.bacc_lo)}, {f3(r.bacc_hi)}]}}"
            E = "--" if pd.isna(r.E) else B(e2(r.E), r.E, "E") + f"\\,{{\\scriptsize[{e2(r.E_lo)}, {e2(r.E_hi)}]}}"
            lat = "--" if pd.isna(r.lat) else B(f"{r.lat:,.0f}", r.lat, "lat")
            out.append(f"{n} & {B(f3(r.auroc), r.auroc, 'auroc')} & {bacc} & {B(p1(r.fnr), r.fnr, 'fnr')} & "
                       f"{B(p1(r.fpr), r.fpr, 'fpr')} & {lat} & {E} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_genres(lang):
    """value in the genre, with the change against the other genres in small type"""
    panels = [("auroc", "AUROC"), ("bacc", "BAcc"), ("fnr", "FNR (\\%)"), ("fpr", "FPR (\\%)"),
              ("lat", {"en": "Latency (ms)", "zh": "时延 (ms)"}[lang]), ("E", "$E$")]
    H = (r"\textbf{%s} & " % {"en": "Verifier", "zh": "核验器"}[lang]) + " & ".join(bold(x) for x in GEN[lang]) + r" \\"
    out = [r"\begin{tabular}{@{}l " + "r " * 8 + "@{}}", r"\toprule", H]
    for m, lab in panels:
        out += [r"\midrule", r"\multicolumn{9}{@{}l}{\textbf{%s}} \\" % lab]
        for n in ROWS:
            x = g[g.verifier == n].set_index("genre")
            if x[m].isna().all():
                continue
            cells = []
            for gg in GENRES:
                v = x.loc[gg, m]
                col = g[(g.genre == gg) & g.verifier.isin(ROWS)][m].dropna()
                top = col.min() if m in ("fnr", "fpr", "lat") else col.max()
                if m in ("auroc", "bacc"):
                    val, d = f3(v), s1(100 * x.loc[gg, "d_" + m])
                elif m in ("fnr", "fpr"):
                    val, d = p1(v), s1(100 * x.loc[gg, "d_" + m])
                elif m == "lat":
                    val, d = f"{v:,.0f}", f"{x.loc[gg, 'lat_ratio']:.1f}$\\times$"
                else:
                    val, d = e2(v), f"{x.loc[gg, 'd_E']:.2f}$\\times$"
                if abs(v - top) < 1e-12:
                    val = bold(val)
                star = r"$^{*}$" if str(x.loc[gg].get("d_" + m + "_sig")) == "True" else ""
                cells.append(f"{val}\\,{{\\tiny {d}{star}}}")
            out.append(f"{n} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_length(lang):
    H = (r"\textbf{%s} & " % {"en": "Genre", "zh": "体裁"}[lang]) + " & ".join(bold(b) for b in BLAB) + r" \\"
    gm = lambda s_: float(np.exp(np.log(s_.dropna()).mean()))
    means = c.groupby(["genre", "bin"]).agg(auroc=("auroc", "mean"), bacc=("bacc", "mean"), fnr=("fnr", "mean"),
                                            fpr=("fpr", "mean"), E=("E", gm))
    panels = [("AUROC / BAcc", ("auroc", "bacc"), max), ("FNR / FPR (\\%)", ("fnr", "fpr"), min), ("$E$", ("E",), max)]
    out = [r"\begin{tabular}{@{}l " + "c " * 6 + "@{}}", r"\toprule", H]
    for lab, ms, better in panels:
        out += [r"\midrule", r"\multicolumn{7}{@{}l}{\textbf{%s}} \\" % lab]
        for gg, gl in zip(GENRES, GFULL[lang]):
            cells = []
            for b in BINS:
                if (gg, b) not in means.index:
                    cells.append(""); continue
                col = means.xs(b, level="bin")
                parts = []
                for m in ms:
                    v = means.loc[(gg, b), m]
                    t = f3(v) if m in ("auroc", "bacc") else (p1(v) if m in ("fnr", "fpr") else e2(v))
                    parts.append(bold(t) if v == better(col[m]) else t)
                cells.append(" / ".join(parts))
            out.append(f"{gl} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_task(lang):
    T = {"en": ["Grounded QA", "Generic summary", "Topic-focused summary"], "zh": ["有依据问答", "一般摘要", "主题摘要"]}[lang]
    tasks = ["qa", "summary", "topic_summary"]
    H1 = (r" & \multicolumn{3}{c}{\textbf{AUROC}} & \multicolumn{3}{c}{\textbf{BAcc}} & \multicolumn{3}{c}{\textbf{$E$}} \\")
    H2 = (r"\textbf{%s} & " % {"en": "Verifier", "zh": "核验器"}[lang]) + " & ".join(["QA", "Sum.", "Topic"] * 3 if lang == "en" else ["问答", "摘要", "主题"] * 3) + r" \\"
    out = [r"\begin{tabular}{@{}l ccc ccc ccc@{}}", r"\toprule", H1, r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}", H2, r"\midrule"]
    for n in ROWS:
        x = tk[tk.verifier == n].set_index("task")
        cells = []
        for m in ["auroc", "bacc", "E"]:
            vals = [x.loc[t, m] for t in tasks]
            top = np.nanmax(vals) if not all(pd.isna(vals)) else None
            for v in vals:
                t_ = f3(v) if m != "E" else e2(v)
                cells.append(bold(t_) if top is not None and pd.notna(v) and v == top else t_)
        out.append(f"{n} & " + " & ".join(cells) + r" \\")
    med = tk.groupby("task")[["auroc", "bacc"]].median()
    out += [r"\midrule", ({"en": "Median", "zh": "中位数"}[lang]) + " & " + " & ".join(f3(med.loc[t, "auroc"]) for t in tasks) + " & " +
            " & ".join(f3(med.loc[t, "bacc"]) for t in tasks) + r" & & & \\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_task_within(lang):
    G2 = {"en": {"meetings": "Meetings", "interviews": "Interviews"}, "zh": {"meetings": "会议", "interviews": "访谈"}}[lang]
    H1 = r" & \multicolumn{2}{c}{\textbf{%s}} & \multicolumn{2}{c}{\textbf{%s}} \\" % (G2["meetings"], G2["interviews"])
    H2 = (r"\textbf{%s} & " % {"en": "Verifier", "zh": "核验器"}[lang]) + " & ".join(
        ({"en": ["Generic", "Topic-focused"], "zh": ["一般", "主题"]}[lang]) * 2) + r" \\"
    out = [r"\begin{tabular}{@{}l cc cc@{}}", r"\toprule", H1, r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", H2, r"\midrule"]
    for n in ROWS:
        cells = []
        for gg in ["meetings", "interviews"]:
            r = tw[(tw.verifier == n) & (tw.genre == gg)].iloc[0]
            star = r"$^{*}$" if str(r.d_bacc_sig) == "True" else ""
            d = 100 * r.d_bacc
            cells += [f3(r.bacc_summary), f"{f3(r.bacc_topic)}\\,{{\\tiny {s1(d)}{star}}}"]
        out.append(f"{n} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_summ_ref(lang):
    H1 = {"en": r" & \multicolumn{2}{c}{\textbf{Verifiers lower}} & \multicolumn{2}{c}{\textbf{Median $\Delta$BAcc}} \\",
          "zh": r" & \multicolumn{2}{c}{\textbf{下降的核验器数}} & \multicolumn{2}{c}{\textbf{$\Delta$BAcc 中位数}} \\"}[lang]
    H = {"en": r"\textbf{Genre} & All genres & Summarization only & All genres & Summarization only \\",
         "zh": r"\textbf{体裁} & 全部体裁 & 仅摘要体裁 & 全部体裁 & 仅摘要体裁 \\"}[lang]
    out = [r"\begin{tabular}{@{}l c c r r@{}}", r"\toprule", H1, r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", H, r"\midrule"]
    for gg, gl in zip(GENRES, GFULL[lang]):
        if gg == "web":
            continue
        x, y = g[g.genre == gg], gs[gs.genre == gg]
        la = int(((x.d_bacc < 0) & (x.d_bacc_sig == True)).sum()); ls = int(((y.d_bacc < 0) & (y.d_bacc_sig == True)).sum())
        out.append(f"{gl} & {la}/{len(x)} & {ls}/{len(y)} & {s1(100 * x.d_bacc.median())} & {s1(100 * y.d_bacc.median())} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_ranks(lang):
    H = (r"\textbf{%s} & \textbf{%s} & " % ({"en": "Verifier", "zh": "核验器"}[lang], {"en": "Natural", "zh": "自然分布"}[lang])) + \
        " & ".join(bold(x) for x in GEN[lang]) + r" \\"
    out = [r"\begin{tabular}{@{}l c " + "c " * 8 + "@{}}", r"\toprule", H]
    for m, lab in [("bacc", {"en": "By BAcc", "zh": "按 BAcc"}[lang]), ("E", {"en": "By $E$", "zh": "按 $E$"}[lang])]:
        rows = [n for n in ROWS if pd.notna(o.set_index("verifier").loc[n, m])]
        nat = o.set_index("verifier").loc[rows, m].rank(ascending=False)
        gr = g[g.verifier.isin(rows)].pivot(index="verifier", columns="genre", values=m).rank(ascending=False)
        lr = L[L.verifier.isin(rows)].pivot(index="verifier", columns="genre", values=m).rank(ascending=False)
        out += [r"\midrule", r"\multicolumn{10}{@{}l}{\textbf{%s}} \\" % lab]
        for n in rows:
            cells = []
            for gg in GENRES:
                a_, b_ = int(gr.loc[n, gg]), int(lr.loc[n, gg])
                t = f"{a_} / {b_}"
                cells.append(bold(t) if a_ == 1 or b_ == 1 else t)
            out.append(f"{n} & {int(nat[n])} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_coverage(lang):
    H = (r"\textbf{%s} & " % {"en": "Verifier", "zh": "核验器"}[lang]) + " & ".join(bold(x) for x in GEN[lang]) + r" \\"
    out = [r"\begin{tabular}{@{}l " + "c " * 8 + "@{}}", r"\toprule", H, r"\midrule"]
    for n in ROWS:
        x = g[g.verifier == n].set_index("genre")
        if (x.coverage >= 0.9995).all():
            continue
        out.append(f"{n} & " + " & ".join(
            (f"{100 * x.loc[gg, 'coverage']:.1f} ({f3(x.loc[gg, 'bacc_fail_wrong'])})" if x.loc[gg, "coverage"] < 0.9995 else "100")
            for gg in GENRES) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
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
\subsection{Overall performance}
\label{sec:r-overall}

Table~\ref{tab:overall} and Figure~\ref{fig:quality-latency} give the values on the natural distribution, the numbers a leaderboard would report and the reference for everything below. Quality is tightly bunched while latency spreads over more than two orders of magnitude, so the efficiency ranking is decided mostly by speed among verifiers of similar quality. Two verifiers have unscored targets (Appendix Table~\ref{tab:coverage}): HHEM-2.1-Open fails on 12.5\% of report targets, which costs it 9 points of BAcc there when failures count as wrong, and Claude Sonnet 5.5 on one target.

<<TAB_OVERALL>>

<<FIG_QL>>

% ---------------------------------------------------------------------
\subsection{Genre gaps}
\label{sec:r-gaps}

Table~\ref{tab:genres} gives each verifier's values in each genre, with the change against all other genres beside each value. Reading down a column shows whether a genre is hard for every verifier or only for some; reading across the AUROC and BAcc blocks together separates a loss of separation (both fall) from a threshold that no longer fits (BAcc falls, AUROC holds). The FNR and FPR blocks show the direction of the errors, and the latency block shows that cost tracks source length rather than verifier quality.

<<TAB_GENRES>>

% ---------------------------------------------------------------------
\subsection{Task}
\label{sec:r-task}

Genre and task are partly tied: all grounded-QA targets are in web, and topic-focused summaries occur only in meetings and interviews. Table~\ref{tab:task} compares the three tasks, Table~\ref{tab:task-within} compares generic and topic-focused summaries inside the same two genres, and Table~\ref{tab:summ-ref} recomputes the genre gaps against the other summarization genres only, so that grounded QA does not enter the reference. The topic-focused targets come mostly from one dataset, so this contrast mixes task and dataset.

<<TAB_TASK>>

<<TAB_TASK_WITHIN>>

<<TAB_SUMM_REF>>

% ---------------------------------------------------------------------
\subsection{Equal length}
\label{sec:r-length}

Table~\ref{tab:length} compares genres within the same source-length bin, so each column holds sources of similar length; reading down a column removes length as an explanation, and reading along a row shows how a genre changes as its sources grow. Every news source above 2K tokens comes from the multi-document sets of DiverseSumm, so the long-news cells describe that dataset rather than news in general.

<<TAB_LENGTH>>

% ---------------------------------------------------------------------
\subsection{Rankings}
\label{sec:r-rank}

Figure~\ref{fig:rank} follows each verifier's rank from the natural distribution into each genre, and Table~\ref{tab:ranks} gives the ranks in each genre next to those at equal length. A verifier that changes rank in the genre but not at equal length is moved by source length; one that changes in both is moved by the genre itself.

<<FIG_RANK>>

<<TAB_RANKS>>

% ---------------------------------------------------------------------
\subsection{Findings and answer to RQ1}
\label{sec:r-answer}

\textbf{Finding 1:} \emph{On the natural distribution the local verifiers differ by 11 points of BAcc but by a factor of 173 in latency, and the most accurate local verifier is not the most efficient.} Claude Sonnet 5.5 has the highest BAcc (0.734); among local verifiers FactCG (0.698), AlignScore-large (0.683) and MiniCheck-FT5 (0.680) have overlapping intervals. ROUGE-L is the most efficient ($E = 2.96$) because it is by far the fastest at near-average quality; FactCG ($2.21$) and AlignScore-large ($2.08$) are the efficient accurate verifiers, while SummaC-Conv and InFusE reach less than a third of the pool average.

\textbf{Finding 2:} \emph{Quality measured on the other genres does not hold in narrative, papers and dialogue, and the loss is one of separation, not only of the threshold.} BAcc falls significantly for 8, 6 and 5 of the 9 verifiers, in most cases together with AUROC. Narrative lowers every local verifier, by 5.5 to 11.8 points of BAcc; in papers the strongest verifiers lose most (FactCG $-13.3$, Claude Sonnet 5.5 $-12.3$, HHEM-2.1-Open $-11.1$). No genre is a uniform failure: in narrative only Claude Sonnet 5.5 holds. Some verifiers fall to chance: SummaC-Conv and ROUGE-L in reports, FactCC in interviews, and FactCC and ROUGE-L in narrative.

\textbf{Finding 3:} \emph{One threshold tuned on the mixed set errs in opposite directions in different genres, and efficiency moves further than quality.} In web every verifier becomes stricter (FNR up by 6.1 to 44.0 points), and in narrative most do; in papers and reports every verifier becomes more lenient (FPR up by 3.9 to 74.2 points). Latency follows source length, so $E$ drops to a median 0.12 and 0.19 of its value on the other genres in narrative and papers and rises 3.1-fold in web.

\textbf{Finding 4:} \emph{Task shapes the gaps as much as genre: verifiers are strict on grounded QA and lenient on summaries, topic-focused summaries are easier than generic ones of the same genre, and the dialogue gap is largely a contrast with QA.} Grounded QA is not harder than generic summarization (median BAcc 0.646 against 0.607), but the errors differ: on QA verifiers reject many supported answers (median FNR 56\% against 24\%), on summaries they accept many unsupported sentences (FPR 46\% against 15\%). Inside meetings and interviews every verifier does better on topic-focused than on generic summaries, by 0.4 to 13.6 points of BAcc, significantly in 14 of 18 cases. Measured against the other summarization genres only, dialogue lowers 2 instead of 5 verifiers and meetings none instead of 2, while papers (6 verifiers) and narrative (6) remain.

\textbf{Finding 5:} \emph{At equal source length most of the narrative gap disappears, but papers stay low and lenient in every length bin, web stays strict, and the longest sources are verified at chance.} Papers reach a BAcc of only 0.56 to 0.58 and an FPR of 64 to 72\% in all their bins. Within sources under 512 tokens, web has an FNR of 56\% against 24 to 39\% for the other genres. The long news sources, all from DiverseSumm's multi-document sets, have an AUROC of 0.53 and 0.48 while reports of the same length reach 0.70 and 0.75, and $E$ falls to 0.02 to 0.09 for news above 4K tokens and narrative at 4--8K. Against the other genres in the same bins, BAcc still falls significantly for 3 to 4 verifiers in news, papers, interviews, web, dialogue and narrative.

\textbf{Finding 6:} \emph{The verifier ranking measured on the mixed benchmark holds in news, meetings and interviews but reverses in papers and web, also at equal length, and the most efficient verifier overall is first in only three genres.} In papers AlignScore-large moves to first, Claude Sonnet 5.5 to third, and FactCG falls significantly below AlignScore-large, MiniCheck-FT5 and InFusE, and it is still fifth at equal length; in web HHEM-2.1-Open moves from fifth to second, significantly past AlignScore-large, MiniCheck-FT5 and FactCG. By $E$, ROUGE-L stays first only in web, meetings and interviews; AlignScore-large is first in news, papers and reports, and FactCG in dialogue and narrative.

\textbf{Answer to RQ1.} Verifier efficiency does not transfer across genres. A score on a mixed benchmark does not tell how well a verifier will do in a given genre or in which direction it will err (Findings~2 and~3); part of what looks like a genre effect is a task effect (Finding~4), but papers and narrative stay hard against summarization genres alone, and the drops are not explained by source length alone (Finding~5); and the verifier that a mixed benchmark selects is not the right choice in every genre (Finding~6). Parts of it carry over: the ranking holds in news, meetings and interviews, and meetings show no clear drop. Which genres can stand in for each other is mapped in RQ3, and why efficiency fails in papers, narrative, dialogue and web is the subject of RQ2.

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

\appendix
\section{Coverage}
\label{app:coverage}

<<TAB_COVERAGE>>

\end{document}
"""

ZH_BODY = r"""% =====================================================================
\section{RQ1：核验器效率能否跨体裁迁移？}
\label{sec:rq1}

% ---------------------------------------------------------------------
\subsection{总体表现}
\label{sec:r-overall}

表~\ref{tab:overall}~和图~\ref{fig:quality-latency}~给出自然分布上的数值，即排行榜会报告的数字，也是后面所有比较的参照。质量集中在很窄的范围内，时延却跨越两个以上数量级，因此在质量相近的核验器之间，效率排名主要由速度决定。有两个核验器存在没有分数的目标句（附录表~\ref{tab:coverage}）：HHEM-2.1-Open 在报告上有 12.5\% 的目标句失败，把失败计为错误时它在报告上的 BAcc 低 9 个点；Claude Sonnet 5.5 只有 1 条失败。

<<TAB_OVERALL>>

<<FIG_QL>>

% ---------------------------------------------------------------------
\subsection{体裁差距}
\label{sec:r-gaps}

表~\ref{tab:genres}~给出每个核验器在每个体裁上的数值，每个数值旁标出它相对其他所有体裁的变化。沿一列往下看，可以判断一个体裁是对所有核验器都难，还是只对部分核验器难；把 AUROC 和 BAcc 两块对照着看，可以区分区分能力的丧失（两者都下降）和阈值不再合适（BAcc 下降而 AUROC 不变）。FNR 和 FPR 两块显示错误的方向，时延一块则说明开销随来源长度变化，而不是随核验器质量变化。

<<TAB_GENRES>>

% ---------------------------------------------------------------------
\subsection{任务}
\label{sec:r-task}

体裁和任务部分绑定：有依据问答的目标句全部在网页体裁中，主题摘要只出现在会议和访谈中。表~\ref{tab:task}~比较三种任务，表~\ref{tab:task-within}~在会议和访谈内部比较一般摘要与主题摘要，表~\ref{tab:summ-ref}~只以其他摘要体裁为参照重新计算体裁差距，使有依据问答不进入参照。主题摘要的目标句主要来自一个数据集，因此这一对比同时混有任务和数据集的差异。

<<TAB_TASK>>

<<TAB_TASK_WITHIN>>

<<TAB_SUMM_REF>>

% ---------------------------------------------------------------------
\subsection{相同长度}
\label{sec:r-length}

表~\ref{tab:length}~在同一来源长度档内比较各体裁，每一列的来源长度相近：沿一列往下看可以排除长度的影响，沿一行看则显示一个体裁随来源变长如何变化。2K token 以上的新闻来源全部来自 DiverseSumm 的多文档集合，因此长新闻的格子描述的是这个数据集，而不是一般的新闻。

<<TAB_LENGTH>>

% ---------------------------------------------------------------------
\subsection{排名}
\label{sec:r-rank}

图~\ref{fig:rank}~追踪每个核验器从自然分布到各体裁的名次，表~\ref{tab:ranks}~把每个体裁上的名次与相同长度下的名次并列。在体裁上名次变化、在相同长度下不变的核验器，是被来源长度影响的；两者都变的，是被体裁本身影响的。

<<FIG_RANK>>

<<TAB_RANKS>>

% ---------------------------------------------------------------------
\subsection{发现与 RQ1 的答案}
\label{sec:r-answer}

\textbf{发现 1：}\emph{在自然分布上，本地核验器的 BAcc 相差 11 个点，时延却相差 173 倍；最准确的本地核验器并不是效率最高的。}Claude Sonnet 5.5 的 BAcc 最高（0.734）；本地核验器中 FactCG（0.698）、AlignScore-large（0.683）和 MiniCheck-FT5（0.680）的区间相互重叠。ROUGE-L 效率最高（$E = 2.96$），因为它在质量接近平均的同时快得多；FactCG（$2.21$）和 AlignScore-large（$2.08$）是又准又高效的核验器，而 SummaC-Conv 和 InFusE 不到池平均水平的三分之一。

\textbf{发现 2：}\emph{在其他体裁上测得的质量，在叙事、论文和对话上不成立，而且丧失的是区分能力，不只是阈值。}9 个核验器中分别有 8、6 和 5 个 BAcc 显著下降，大多同时伴随 AUROC 下降。叙事使所有本地核验器下降，BAcc 降 5.5 到 11.8 个点；论文上最强的核验器下降最多（FactCG $-13.3$、Claude Sonnet 5.5 $-12.3$、HHEM-2.1-Open $-11.1$）。没有统一失效体裁：在叙事上只有 Claude Sonnet 5.5 保持住了。有的核验器降到接近随机：报告上的 SummaC-Conv 和 ROUGE-L，访谈上的 FactCC，叙事上的 FactCC 和 ROUGE-L。

\textbf{发现 3：}\emph{按混合数据调好的同一个阈值，在不同体裁上朝相反方向出错；效率的变化比质量更大。}在网页上所有核验器都变得更严（FNR 上升 6.1 到 44.0 个点），叙事上多数也是如此；在论文和报告上所有核验器都变得更松（FPR 上升 3.9 到 74.2 个点）。时延随来源长度变化，因此 $E$ 在叙事和论文上降到其他体裁上的 0.12 和 0.19 倍（中位数），在网页上升到 3.1 倍。

\textbf{发现 4：}\emph{任务对差距的影响不亚于体裁：核验器对有依据问答判得严、对摘要判得松；同一体裁内，主题摘要比一般摘要容易；对话的差距主要来自与问答的对比。}有依据问答并不比一般摘要难（BAcc 中位数 0.646 对 0.607），但错误不同：在问答上核验器拒绝大量受支持的回答（FNR 中位数 56\% 对 24\%），在摘要上则接受大量不受支持的句子（FPR 46\% 对 15\%）。在会议和访谈内部，所有核验器在主题摘要上都比在一般摘要上好，BAcc 高 0.4 到 13.6 个点，18 个组合中 14 个显著。只以其他摘要体裁为参照时，对话上显著下降的核验器从 5 个变为 2 个，会议从 2 个变为 0 个，而论文（6 个）和叙事（6 个）不变。

\textbf{发现 5：}\emph{在相同来源长度下，叙事的差距大部分消失，但论文在每个长度档都偏低且过松，网页仍然过严，最长的来源接近随机。}论文在它的所有长度档上 BAcc 只有 0.56 到 0.58，FPR 高达 64\% 到 72\%。在 512 token 以下的来源中，网页的 FNR 为 56\%，其他体裁为 24\% 到 39\%。长新闻来源全部来自 DiverseSumm 的多文档集合，AUROC 为 0.53 和 0.48，而同样长度的报告达到 0.70 和 0.75；4K token 以上的新闻和 4--8K 的叙事 $E$ 只有 0.02 到 0.09。与同一长度档内的其他体裁相比，新闻、论文、访谈、网页、对话和叙事上仍各有 3 到 4 个核验器 BAcc 显著下降。

\textbf{发现 6：}\emph{混合基准上测得的核验器排名在新闻、会议和访谈上成立，在论文和网页上反转，且在相同长度下仍然反转；总体效率最高的核验器只在三个体裁上排第一。}在论文上，AlignScore-large 升到第一，Claude Sonnet 5.5 降到第三，FactCG 显著落到 AlignScore-large、MiniCheck-FT5 和 InFusE 之后，在相同长度下仍是第五；在网页上，HHEM-2.1-Open 从第五升到第二，显著超过 AlignScore-large、MiniCheck-FT5 和 FactCG。按 $E$ 排名，ROUGE-L 只在网页、会议和访谈上保持第一；AlignScore-large 在新闻、论文和报告上排第一，FactCG 在对话和叙事上排第一。

\textbf{RQ1 的答案。}核验器效率不能跨体裁迁移。混合基准上的分数既不能说明核验器在某个体裁上的表现，也不能说明它会朝哪个方向出错（发现 2、3）；看起来是体裁效应的部分差距其实来自任务（发现 4），但只与摘要体裁比较时论文和叙事仍然难，这些下降也不能仅用来源长度解释（发现 5）；混合基准选出的核验器并不是在每个体裁上都是正确的选择（发现 6）。其中一部分可以延续：排名在新闻、会议和访谈上成立，会议上也没有明显下降。哪些体裁可以互相替代由 RQ3 刻画，效率为什么在论文、叙事、对话和网页上失效由 RQ2 研究。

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

\appendix
\section{覆盖率}
\label{app:coverage}

<<TAB_COVERAGE>>

\end{document}
"""

CAP = {
 "en": dict(
  overall="Overall performance on the natural distribution, one configuration per method; BAcc and $E$ with 95\\% intervals. Bold: best in each column. Claude Sonnet 5.5 has no AUROC yet and no comparable latency.",
  ql="BAcc against latency for the local verifiers; dashed: Pareto frontier.",
  genres="Values in each genre; small type: change against all other genres (points for AUROC, BAcc, FNR and FPR; ratio for latency and $E$). $^{*}$: significant. Bold: best value in each genre.",
  task="Values by task. QA: grounded QA (all in web); Sum.: generic summaries; Topic: topic-focused summaries (meetings and interviews). Bold: best task for each verifier.",
  task_within="BAcc on generic and topic-focused summaries inside the same genre; small type: topic-focused minus generic (points). $^{*}$: significant.",
  summ_ref="Verifiers whose BAcc falls significantly in each genre, against all other genres and against the other summarization genres only.",
  length="By genre and source length (tokens), averaged over verifiers ($E$: geometric mean). Bold: best in each bin.",
  rk="Rank of each verifier by BAcc (top) and by $E$ (bottom).",
  ranks="Rank in each genre / rank at equal length. Bold: first place.",
  coverage="Verifiers with unscored targets: share of targets scored (\\%), with BAcc when failures count as wrong in parentheses."),
 "zh": dict(
  overall="自然分布上的总体表现，每种方法取一个配置；BAcc 和 $E$ 附 95\\% 区间。粗体：每列最好的值。Claude Sonnet 5.5 暂无 AUROC，时延不可比。",
  ql="本地核验器的 BAcc 与时延；虚线：帕累托前沿。",
  genres="各体裁上的数值；小字：相对其他所有体裁的变化（AUROC、BAcc、FNR、FPR 为点数，时延和 $E$ 为倍数）。$^{*}$：显著。粗体：每个体裁中最好的值。",
  task="按任务的数值。问答：有依据问答（全部在网页中）；摘要：一般摘要；主题：主题摘要（会议和访谈）。粗体：每个核验器表现最好的任务。",
  task_within="同一体裁内一般摘要和主题摘要上的 BAcc；小字：主题减一般（点）。$^{*}$：显著。",
  summ_ref="各体裁上 BAcc 显著下降的核验器数，分别以全部其他体裁和仅其他摘要体裁为参照。",
  length="按体裁和来源长度（token），取各核验器的平均（$E$ 为几何平均）。粗体：每个长度档中最好的值。",
  rk="每个核验器按 BAcc（上）和按 $E$（下）的名次。",
  ranks="体裁上的名次 / 相同长度下的名次。粗体：第一名。",
  coverage="有失败条目的核验器：有分数的目标句比例（\\%），括号内为把失败计为错误时的 BAcc。")}

for lang, path, body in [("en", EN, EN_BODY), ("zh", ZH, ZH_BODY)]:
    cp = CAP[lang]
    rep = {"<<TAB_OVERALL>>": table(tab_overall(lang), cp["overall"], "tab:overall"),
           "<<FIG_QL>>": fig("figures/rq1_quality_latency.pdf", "0.62\\linewidth", cp["ql"], "fig:quality-latency"),
           "<<TAB_GENRES>>": table(tab_genres(lang), cp["genres"], "tab:genres", r"\scriptsize"),
           "<<TAB_TASK>>": table(tab_task(lang), cp["task"], "tab:task"),
           "<<TAB_TASK_WITHIN>>": table(tab_task_within(lang), cp["task_within"], "tab:task-within"),
           "<<TAB_SUMM_REF>>": table(tab_summ_ref(lang), cp["summ_ref"], "tab:summ-ref"),
           "<<TAB_LENGTH>>": table(tab_length(lang), cp["length"], "tab:length", r"\footnotesize"),
           "<<FIG_RANK>>": fig("figures/rq1_rank_changes.pdf", "\\linewidth", cp["rk"], "fig:rank"),
           "<<TAB_RANKS>>": table(tab_ranks(lang), cp["ranks"], "tab:ranks", r"\footnotesize"),
           "<<TAB_COVERAGE>>": table(tab_coverage(lang), cp["coverage"], "tab:coverage")}
    for k, v in rep.items():
        body = body.replace(k, v)
    src = open(path).read()
    a = src.index("% =====================================================================\n\\section{")
    open(path, "w").write(src[:a] + body)
print("built")

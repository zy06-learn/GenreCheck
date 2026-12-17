# -*- coding: utf-8 -*-
"""Build the RQ1 part of Benchmark Results (EN and ZH) from the analysis. Usage: build_rq1_results_v13_20261203.py ANALYSIS EN_TEX ZH_TEX
v13 (2026-12-03): complete pool (analysis v10): each method enters with its highest-BAcc configuration, now chosen in
code (Qwen3.5-9B among four sizes, Bespoke-MiniCheck-7B among four MiniCheck models; both 27B judges dropped); overall
text, grid verifiers and Findings 1-7 rewritten from the v10 numbers; the per-verifier E grid is split in two tables.
v12: Claude Sonnet 5.5 is the confidence run (stated probability as score; analysis v9); Claude numbers updated.
v11: the main genre table is a length-bin x genre grid (each row one source length), with the median over verifiers
and three verifiers; per-verifier grids in the appendix; the design table is dropped.
v10: length-controlled tables show the token range and the number of targets each genre is compared on, and a
design table lists the length cells used.
v9: genre comparison at equal source length is the main result; numbers x100 with best bold and second underlined;
two tasks (summarization, grounded QA); uncontrolled genre values, AUROC, error and E cells, and coverage in the appendix."""
import sys
import numpy as np
import pandas as pd

V, EN, ZH = sys.argv[1:4]
REN = {"FactCC, chunked": "FactCC"}
o = pd.read_csv(f"{V}/overall.csv"); g = pd.read_csv(f"{V}/genre_gaps.csv"); c = pd.read_csv(f"{V}/length_cells.csv")
L = pd.read_csv(f"{V}/length_gaps.csv"); tk = pd.read_csv(f"{V}/task.csv"); gs = pd.read_csv(f"{V}/genre_gaps_summ.csv")
for x in (o, g, c, L, tk, gs):
    x["verifier"] = x["verifier"].replace(REN)
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GEN = {"en": ["News", "Papers", "Reports", "Web", "Meet.", "Interv.", "Dial.", "Narr."],
       "zh": ["新闻", "论文", "报告", "网页", "会议", "访谈", "对话", "叙事"]}
GFULL = {"en": ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"], "zh": GEN["zh"]}
BINS = ["<=512", "512-1K", "1-2K", "2-4K", "4-8K", ">8K"]
BLAB = [r"$\le$512", "0.5--1K", "1--2K", "2--4K", "4--8K", r"$>$8K"]
FT = ["SummaC-Conv", "InFusE", "AlignScore-large", "MiniCheck-FT5", "Bespoke-MiniCheck-7B", "FactCG", "FactCC", "HHEM-2.1-Open"]
GROUPS = [(FT, {"en": "Fine-tuned checkers", "zh": "微调核验器"}),
          (["Qwen3.5-9B", "Claude Sonnet 5.5"], {"en": "Prompted LLM judges", "zh": "提示式 LLM 判断器"}),
          (["ROUGE-L"], {"en": "Lexical baseline", "zh": "词汇基线"})]
ROWS = [n for names, _ in GROUPS for n in names if n in set(o.verifier)]
VER_ = {"en": "Verifier", "zh": "核验器"}
bold = lambda t: rf"\textbf{{{t}}}"
ul = lambda t: rf"\underline{{{t}}}"
pc = lambda x: "--" if pd.isna(x) else f"{100 * x:.1f}"
e2 = lambda x: "--" if pd.isna(x) else f"{x:.2f}"


EDGES = {"<=512": (0, 512), "512-1K": (512, 1024), "1-2K": (1024, 2048), "2-4K": (2048, 4096), "4-8K": (4096, 8192), ">8K": (8192, None)}
CELLS = c.drop_duplicates(["genre", "bin"])[["genre", "bin", "n", "unsupported", "comparable"]]
kfmt = lambda v: f"{v / 1000:.1f}K".replace(".0K", "K") if v >= 1000 else str(v)


def genre_range(gg):
    """merged token range of a genre's comparable cells, e.g. '$\\le$2K, $>$4K'"""
    bins = [b for b in BINS if ((CELLS.genre == gg) & (CELLS.bin == b) & CELLS.comparable).any()]
    spans = []
    for b in bins:
        lo, hi = EDGES[b]
        if spans and spans[-1][1] == lo:
            spans[-1][1] = hi
        else:
            spans.append([lo, hi])
    lab = {512: "0.5K", 1024: "1K", 2048: "2K", 4096: "4K", 8192: "8K"}
    out = []
    for lo, hi in spans:
        if lo == 0:
            out.append(rf"$\le${lab[hi]}")
        elif hi is None:
            out.append(rf"$>${lab[lo]}")
        else:
            out.append(f"{lab[lo][:-1]}--{lab[hi]}")
    return ", ".join(out)


def genre_n(gg):
    return int(CELLS[(CELLS.genre == gg) & CELLS.comparable].n.sum())


def rank_mark(vals, v, higher=True):
    """bold best, underline second among vals (NaN ignored)"""
    s = sorted([x for x in vals if pd.notna(x)], reverse=higher)
    if pd.isna(v) or not s:
        return None
    if abs(v - s[0]) < 1e-12:
        return "b"
    if len(s) > 1 and abs(v - s[1]) < 1e-12:
        return "u"
    return None


def mark(t, m):
    return bold(t) if m == "b" else (ul(t) if m == "u" else t)


def grouped(fmt, ncol, lang, rows=None):
    out = []
    for names, lab in GROUPS:
        names = [n for n in names if n in (rows or ROWS)]
        if not names:
            continue
        out += [r"\midrule", r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (ncol, lab[lang])]
        out += [fmt(n) for n in names]
    return out


def tab_overall(lang):
    H = f"\\textbf{{{VER_[lang]}}} & \\textbf{{AUROC}} & \\textbf{{BAcc}} & \\textbf{{FNR}} & \\textbf{{FPR}} & \\textbf{{{'Latency (ms)' if lang == 'en' else '时延 (ms)'}}} & \\textbf{{$E$}} \\\\"
    sub = o[o.verifier.isin(ROWS)]

    def fmt(n):
        r = o[o.verifier == n].iloc[0]
        m = lambda col, hi=True: rank_mark(sub[col].tolist(), r[col], hi)
        bacc = mark(pc(r.bacc), m("bacc")) + f"\\,{{\\scriptsize[{pc(r.bacc_lo)}, {pc(r.bacc_hi)}]}}"
        E = "--" if pd.isna(r.E) else mark(e2(r.E), m("E")) + f"\\,{{\\scriptsize[{e2(r.E_lo)}, {e2(r.E_hi)}]}}"
        lat = "--" if pd.isna(r.lat) else mark(f"{r.lat:,.0f}", m("lat", False))
        return (f"{n} & {mark(pc(r.auroc), m('auroc'))} & {bacc} & {mark(pc(r.fnr), m('fnr', False))} & "
                f"{mark(pc(r.fpr), m('fpr', False))} & {lat} & {E} \\\\")
    return "\n".join([r"\begin{tabular}{@{}l c l c c r l@{}}", r"\toprule", H] + grouped(fmt, 7, lang) + [r"\bottomrule", r"\end{tabular}"])


def tab_by_genre(lang, df, m, fmtv, nat_col=True, rows=None, ranges=False):
    """rows verifiers, columns: natural + genres; arrows mark a significant change against the other genres"""
    rows = rows or [n for n in ROWS if df[df.verifier == n][m].notna().any()]
    nat_lab = {"en": "Natural", "zh": "自然分布"}[lang]
    H = f"\\textbf{{{VER_[lang]}}} & \\textbf{{{nat_lab}}} & " + " & ".join(bold(x) for x in GEN[lang]) + r" \\"
    sub = df[df.verifier.isin(rows)]
    higher = m not in ("fnr", "fpr", "lat")

    def fmt(n):
        x = df[df.verifier == n].set_index("genre")
        cells = [mark(fmtv(o.set_index("verifier").loc[n, m]), rank_mark(o[o.verifier.isin(rows)][m].tolist(), o.set_index("verifier").loc[n, m], higher))]
        for gg in GENRES:
            v = x.loc[gg, m]
            t = mark(fmtv(v), rank_mark(sub[sub.genre == gg][m].tolist(), v, higher))
            d, sg = x.loc[gg].get("d_" + m), str(x.loc[gg].get("d_" + m + "_sig")) == "True"
            if sg:
                up = (d > 1) if m == "E" else (d > 0)
                t += r"\,$\uparrow$" if up else r"\,$\downarrow$"
            cells.append(t)
        return f"{n} & " + " & ".join(cells) + r" \\"
    out = [r"\begin{tabular}{@{}l c " + "c " * 8 + "@{}}", r"\toprule", H]
    if ranges:
        rl = {"en": "Tokens compared", "zh": "比较的长度"}[lang]
        nl = {"en": "Targets", "zh": "目标句数"}[lang]
        al = {"en": "all", "zh": "全部"}[lang]
        out += [rf"\emph{{\scriptsize {rl}}} & {{\scriptsize {al}}} & " + " & ".join(
                    r"{\scriptsize\begin{tabular}[t]{@{}c@{}}" + genre_range(gg).replace(", ", r"\\") + r"\end{tabular}}" for gg in GENRES) + r" \\",
                rf"\emph{{\scriptsize {nl}}} & {{\scriptsize {kfmt(len_total())}}} & " + " & ".join(
                    rf"{{\scriptsize {kfmt(genre_n(gg))}}}" for gg in GENRES) + r" \\"]
    out += grouped(fmt, 10, lang, rows)
    agg = (lambda s_: float(np.exp(np.log(s_.dropna()).mean()))) if m == "E" else (lambda s_: s_.mean())
    meanlab = {"en": "Mean" if m != "E" else "Geometric mean", "zh": "平均" if m != "E" else "几何平均"}[lang]
    out += [r"\midrule", f"{meanlab} & {fmtv(agg(o[o.verifier.isin(rows)][m]))} & " +
            " & ".join(fmtv(agg(sub[sub.genre == gg][m])) for gg in GENRES) + r" \\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


import json as _json
NUM = _json.load(open(f"{V}/numbers.json"))
_cnt = pd.read_csv(f"{V}/genre_bin_counts.csv")
ALLN = {(r.genre, r.bin): (int(r.n), int(r.unsupported)) for r in _cnt.itertuples()}


def len_total():
    return int(NUM["analysis_targets"])


def tab_grid(lang, panels, higher=True):
    """rows = length bins, columns = genres; only cells used in the length-controlled comparison.
    panels: list of (label, metric, fmt, verifiers or None for the aggregate over all verifiers)."""
    H = f"\\textbf{{{'Tokens' if lang == 'en' else '长度'}}} & " + " & ".join(bold(x) for x in GEN[lang]) + r" \\"
    out = [r"\begin{tabular}{@{}l " + "c " * 8 + "@{}}", r"\toprule", H]
    cc = c[c.comparable.astype(str) == "True"]
    for lab, m, fmtv, ver in panels:
        sub = cc[cc.verifier.isin(ver or ROWS)]
        agg = (lambda s_: float(np.exp(np.log(s_.dropna()).mean())) if s_.notna().any() else np.nan) if m == "E" else \
              (lambda s_: s_.median())
        val = sub.groupby(["bin", "genre"])[m].agg(agg)
        out += [r"\midrule", r"\multicolumn{9}{@{}l}{\emph{%s}} \\" % lab]
        hb = higher and m not in ("fnr", "fpr")
        for b, bl in zip(BINS, BLAB):
            row = [val.get((b, gg), np.nan) for gg in GENRES]
            out.append(f"{bl} & " + " & ".join("" if pd.isna(v) else mark(fmtv(v), rank_mark(row, v, hb)) for v in row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def grid_panels(lang, m, fmtv, vers, agg_first=True):
    aggl = {"en": f"Median over the {len(ROWS)} verifiers" if m != "E" else "Geometric mean over the local verifiers",
            "zh": f"{len(ROWS)} 个核验器的中位数" if m != "E" else "本地核验器的几何平均"}[lang]
    return ([(aggl, m, fmtv, None)] if agg_first else []) + [(v, m, fmtv, [v]) for v in vers]


def tab_task(lang):
    T = {"en": ("Summ.", "QA"), "zh": ("摘要", "问答")}[lang]
    H1 = r" & \multicolumn{2}{c}{\textbf{AUROC}} & \multicolumn{2}{c}{\textbf{BAcc}} & \multicolumn{2}{c}{\textbf{FNR}} & \multicolumn{2}{c}{\textbf{FPR}} \\"
    H2 = f"\\textbf{{{VER_[lang]}}} & " + " & ".join(list(T) * 4) + r" \\"
    out = [r"\begin{tabular}{@{}l cc cc cc cc@{}}", r"\toprule", H1,
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}", H2]

    def fmt(n):
        x = tk[tk.verifier == n].set_index("task")
        cells = []
        for m in ["auroc", "bacc", "fnr", "fpr"]:
            for t in ["summ", "qa"]:
                cells.append(mark(pc(x.loc[t, m]), rank_mark(tk[tk.task == t][m].tolist(), x.loc[t, m], m in ("auroc", "bacc"))))
        return f"{n} & " + " & ".join(cells) + r" \\"
    out += grouped(fmt, 9, lang)
    med = tk.groupby("task")[["auroc", "bacc", "fnr", "fpr"]].mean()
    out += [r"\midrule", ({"en": "Mean", "zh": "平均"}[lang]) + " & " + " & ".join(pc(med.loc[t, m]) for m in ["auroc", "bacc", "fnr", "fpr"] for t in ["summ", "qa"]) + r" \\",
            r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_cells(lang, ms, fmts, better):
    H = f"\\textbf{{{'Genre' if lang == 'en' else '体裁'}}} & " + " & ".join(bold(b) for b in BLAB) + r" \\"
    gm = lambda s_: float(np.exp(np.log(s_.dropna()).mean()))
    means = c.groupby(["genre", "bin"]).agg(auroc=("auroc", "mean"), bacc=("bacc", "mean"), fnr=("fnr", "mean"),
                                            fpr=("fpr", "mean"), E=("E", gm))
    out = [r"\begin{tabular}{@{}l " + "c " * 6 + "@{}}", r"\toprule", H, r"\midrule"]
    for gg, gl in zip(GENRES, GFULL[lang]):
        cells = []
        for b in BINS:
            if (gg, b) not in means.index:
                cells.append(""); continue
            col = means.xs(b, level="bin")
            parts = [mark(f(means.loc[(gg, b), m]), rank_mark(col[m].tolist(), means.loc[(gg, b), m], hb)) for m, f, hb in zip(ms, fmts, better)]
            cells.append(" / ".join(parts))
        out.append(f"{gl} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_summ_ref(lang):
    H1 = {"en": r" & \multicolumn{2}{c}{\textbf{Verifiers lower}} & \multicolumn{2}{c}{\textbf{Median $\Delta$BAcc}} \\",
          "zh": r" & \multicolumn{2}{c}{\textbf{下降的核验器数}} & \multicolumn{2}{c}{\textbf{$\Delta$BAcc 中位数}} \\"}[lang]
    H = {"en": r"\textbf{Genre} & All genres & Summarization & All genres & Summarization \\",
         "zh": r"\textbf{体裁} & 全部体裁 & 仅摘要体裁 & 全部体裁 & 仅摘要体裁 \\"}[lang]
    out = [r"\begin{tabular}{@{}l c c r r@{}}", r"\toprule", H1, r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", H, r"\midrule"]
    s1 = lambda x: (f"+{x:.1f}" if x >= 0 else f"$-${-x:.1f}")
    for gg, gl in zip(GENRES, GFULL[lang]):
        if gg == "web":
            continue
        x, y = g[g.genre == gg], gs[gs.genre == gg]
        la = int(((x.d_bacc < 0) & (x.d_bacc_sig == True)).sum()); ls = int(((y.d_bacc < 0) & (y.d_bacc_sig == True)).sum())
        out.append(f"{gl} & {la}/{len(x)} & {ls}/{len(y)} & {s1(100 * x.d_bacc.median())} & {s1(100 * y.d_bacc.median())} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def tab_coverage(lang):
    H = f"\\textbf{{{VER_[lang]}}} & " + " & ".join(bold(x) for x in GEN[lang]) + r" \\"
    out = [r"\begin{tabular}{@{}l " + "c " * 8 + "@{}}", r"\toprule", H, r"\midrule"]
    for n in ROWS:
        x = g[g.verifier == n].set_index("genre")
        if (x.coverage >= 0.9995).all():
            continue
        out.append(f"{n} & " + " & ".join((f"{100 * x.loc[gg, 'coverage']:.1f} ({pc(x.loc[gg, 'bacc_fail_wrong'])})"
                                           if x.loc[gg, "coverage"] < 0.9995 else "100") for gg in GENRES) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def table(body, cap, label, size=r"\small", sep="4pt"):
    return "\n".join([r"\begin{table}[H]", r"\centering", size, rf"\setlength{{\tabcolsep}}{{{sep}}}", body,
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

Table~\ref{tab:overall} and Figure~\ref{fig:quality-latency} give the values on the natural distribution, the reference for everything below. Each method enters with its configuration of highest BAcc: Qwen3.5-9B among the four Qwen3.5 sizes and Bespoke-MiniCheck-7B among the four MiniCheck models. Quality is bunched while latency spans more than two orders of magnitude, and latency follows design and model size. InFusE, built for long and diverse summarization, grows a premise from the document for every summary sentence and calls its NLI model many times, and that model is trained on NLI data only. Qwen3.5-9B and Bespoke-MiniCheck-7B are the largest local models; Qwen3.5-9B reads the whole source and generates a short reply, Bespoke-MiniCheck-7B reads chunks of up to 32K tokens. HHEM-2.1-Open, a hallucination detector for retrieval-augmented generation, reads whole sources without a length cap in one pass; it is lenient on summaries, and part of its training data is the RAGTruth training set, which may favour it on the RAGTruth targets in web. SummaC-Conv scores every pair of source and summary sentences. Qwen3.5-9B is scored by the log-odds of yes against no at the answer token of its reply. Claude Sonnet 5.5 is scored by the probability (0--100) that it states for each claim in the same reply as its yes/no answer, because the API returns no token probabilities; with the yes/no answer alone its AUROC would equal its BAcc at a threshold of 0.5 (73.4), and the stated probability raises it to 81.6. Unscored targets are listed in Appendix Table~\ref{tab:coverage}.

<<TAB_OVERALL>>

<<FIG_QL>>

% ---------------------------------------------------------------------
\subsection{Genre gaps at equal length}
\label{sec:r-gaps}

Genres differ strongly in source length, and no length holds all eight: web and dialogue have almost no sources above 512 tokens, papers and reports almost none below 1K. Genres are therefore compared row by row in Table~\ref{tab:grid}. Each target goes into one of six bins by the token length of its source ($\le$512, 0.5--1K, 1--2K, 2--4K, 4--8K, $>$8K), each row of the table is one bin, and reading along a row compares genres at the same length. A cell is filled when the genre has at least 100 targets and at least 20 of each class in that bin and another genre is filled in the same row; the 22 filled cells hold 41{,}483 of the 42{,}141 targets, and every row holds two to four genres. The table gives the median over the verifiers and three verifiers that span the pool: the most accurate (Claude Sonnet 5.5), the most accurate local one (Qwen3.5-9B) and the cheapest (ROUGE-L). Every verifier is in Appendix Tables~\ref{tab:grid-bacc-all} and~\ref{tab:grid-e-all}.

<<TAB_GRID>>

Tables~\ref{tab:bacc} and~\ref{tab:eff} summarise the rows for each verifier. A genre's value is the unweighted mean of its filled cells (geometric mean for $E$), so every bin counts equally; its gap is that value minus the mean of the other genres' cells in the same rows (a ratio for $E$), with an interval from a bootstrap over sources, and $\uparrow$/$\downarrow$ mark gaps whose interval excludes zero. The first two rows of these tables give the token range each genre is compared on and the number of targets. For example, narrative fills the rows 0.5--1K and 4--8K, so it is compared with news, meetings and interviews in the first and with news, papers and reports in the second. Length is fixed within each row, but genres fill different rows: web and dialogue only the first, reports only those above 2K. Figure~\ref{fig:errors} shows in which direction the errors move; AUROC is in Appendix Table~\ref{tab:auroc}, and the comparison without length control in Appendix Table~\ref{tab:raw}.

<<TAB_BACC>>

<<TAB_EFF>>

<<FIG_ERR>>

% ---------------------------------------------------------------------
\subsection{Summarization and grounded QA}
\label{sec:r-task}

All grounded-QA targets are in web and all others are summaries, so web differs from the other genres in task as well. Table~\ref{tab:task} compares the two tasks; Appendix Table~\ref{tab:summ-ref} recomputes the genre gaps against summarization genres only. QA sources are short, so the efficiency of the two tasks is not compared.

<<TAB_TASK>>

% ---------------------------------------------------------------------
\subsection{Source length}
\label{sec:r-length}

Table~\ref{tab:length} keeps the layout of Table~\ref{tab:grid} for separation (AUROC) and efficiency ($E$): a row compares genres at the same length, and a column follows a genre as its sources grow (FNR and FPR in Appendix Table~\ref{tab:cells}). Every news source above 2K tokens comes from the multi-document sets of DiverseSumm, so the long-news cells describe that dataset.

<<TAB_LENGTH>>

% ---------------------------------------------------------------------
\subsection{Rankings}
\label{sec:r-rank}

Figure~\ref{fig:rank} follows each verifier's rank from the natural distribution into each genre at equal length.

<<FIG_RANK>>

% ---------------------------------------------------------------------
\subsection{Findings and answer to RQ1}
\label{sec:r-answer}

\textbf{Finding 1:} \emph{On the natural distribution the local verifiers differ by 14 points of BAcc but by a factor of 173 in latency, and the most accurate local verifier is not the most efficient.} Claude Sonnet 5.5 has the highest BAcc (74.3) and AUROC (81.6), and Qwen3.5-9B is close behind (73.1, with overlapping intervals), followed by Bespoke-MiniCheck-7B (71.9) and FactCG (69.8). ROUGE-L is the most efficient ($E = 2.93$) because it is by far the fastest, at below-average quality; Qwen3.5-9B ($1.72$), Bespoke-MiniCheck-7B ($1.66$), FactCG ($1.61$) and AlignScore-large ($1.60$) are the efficient accurate verifiers, with overlapping intervals. InFusE and SummaC-Conv reach less than a third of the pool average, because their designs multiply the number of NLI calls.

\textbf{Finding 2:} \emph{At equal source length, quality measured on the other genres still does not hold in papers, web, dialogue, news, interviews and narrative, always with lost separation; no genre is a uniform failure.} BAcc falls significantly for 5 of the 10 verifiers in papers and web, for 4 in dialogue and for 3 in news, interviews and narrative, and AUROC falls significantly with it in all 23 cases. The two most accurate local verifiers, Qwen3.5-9B and Bespoke-MiniCheck-7B, both fall in papers and web. The largest drops are Bespoke-MiniCheck-7B in papers ($-13.2$), Claude Sonnet 5.5 in web ($-12.3$) and papers ($-10.4$), Qwen3.5-9B in papers ($-10.1$) and HHEM-2.1-Open in dialogue ($-10.0$). Meetings lower no verifier. Reports rise for 8 verifiers, because at their lengths they are compared mainly with DiverseSumm's long news, which is verified near chance.

\textbf{Finding 3:} \emph{One threshold tuned on the mixed set errs in opposite directions in different genres, also at equal length.} In web and narrative verifiers become stricter (median FNR $+28.6$ and $+16.4$ points, FPR $-21.8$ and $-15.9$); in papers they become more lenient (FPR $+22.1$), and in news and interviews slightly more lenient (FPR $+4.5$).

\textbf{Finding 4:} \emph{Most of the efficiency gap between genres is source length.} Without length control, a genre's $E$ ranges from 0.21 (narrative) to 2.7 times (web) its value on the other genres; at equal length the median ratio is 0.58 to 0.85 in papers, interviews, news, dialogue and narrative, 1.05 in web and 1.73 in meetings.

\textbf{Finding 5:} \emph{Verifiers are strict on grounded QA and lenient on summaries, and part of the apparent genre gap is a contrast with QA.} QA is not harder than summarization (mean AUROC 71.1 against 70.4, mean BAcc 64.6 against 65.1), but on QA verifiers reject many supported answers (median FNR 54\% against 19\%) and on summaries they accept many unsupported sentences (FPR 42\% against 15\%). Against summarization genres only, dialogue lowers 2 instead of 5 verifiers and meetings none instead of 2, while papers still lower 7 and narrative 6.

\textbf{Finding 6:} \emph{Papers are hard and lenient at every length, and the longest sources are verified near chance.} Papers reach a median BAcc of only 58 to 61 and an FPR of 68 to 71\% in all their bins. DiverseSumm's long news has an AUROC of 56.8 and 55.9 above 4K tokens, while reports of the same length reach 73.5 and 83.1; narrative at 4--8K (63.9) lies within the range of the other long genres. $E$ falls to 0.05 to 0.18 for news above 4K tokens and narrative at 4--8K.

\textbf{Finding 7:} \emph{The verifier ranking measured on the mixed benchmark reverses at equal length in papers, web and reports, and the most efficient verifier overall is first in only three genres.} In papers Qwen3.5-9B is first, Claude Sonnet 5.5 second, AlignScore-large third, InFusE fourth and FactCG sixth, significantly below AlignScore-large and InFusE; in web HHEM-2.1-Open is second, significantly past AlignScore-large and FactCG; in news Qwen3.5-9B is significantly ahead of Claude Sonnet 5.5. By $E$, ROUGE-L stays first only in papers, web and interviews; Qwen3.5-9B is first in news, reports and narrative, Bespoke-MiniCheck-7B in meetings and FactCG in dialogue.

\textbf{Answer to RQ1.} Verifier efficiency does not transfer across genres. At equal source length a score on a mixed benchmark still does not tell how well a verifier will do in a given genre or in which direction it will err (Findings~2 and~3); length explains most of the efficiency gap but not the quality gap (Findings~4 and~6); part of the web and dialogue gap is a task effect, but papers and narrative stay hard among summaries alone (Finding~5); and the verifier that a mixed benchmark selects is not the right choice in every genre (Finding~7). Meetings is the one genre where no verifier loses BAcc and the ranking holds. Which genres can stand in for each other is mapped in RQ3, and why efficiency fails in the others is the subject of RQ2.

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

\clearpage
\appendix
\section{Additional RQ1 Results}
\label{app:rq1}

<<TAB_GRID_BACC_ALL>>

<<TAB_GRID_E_ALL>>

<<TAB_AUROC>>

<<TAB_CELLS>>

<<TAB_RAW>>

<<TAB_SUMM_REF>>

<<TAB_COVERAGE>>

\end{document}
"""

ZH_BODY = r"""% =====================================================================
\section{RQ1：核验器效率能否跨体裁迁移？}
\label{sec:rq1}

% ---------------------------------------------------------------------
\subsection{总体表现}
\label{sec:r-overall}

表~\ref{tab:overall}~和图~\ref{fig:quality-latency}~给出自然分布上的数值，作为后面所有比较的参照。每种方法取 BAcc 最高的配置：Qwen3.5 的四个尺寸中取 Qwen3.5-9B，MiniCheck 的四个模型中取 Bespoke-MiniCheck-7B。质量集中在很窄的范围内，时延却跨越两个以上数量级，时延由设计和模型规模决定。InFusE 针对长文本和多样的摘要任务，对每个摘要句从文档中逐步扩展前提并多次调用 NLI 模型，而该模型只在 NLI 数据上训练。Qwen3.5-9B 和 Bespoke-MiniCheck-7B 是最大的两个本地模型；Qwen3.5-9B 读入整篇来源并生成一段简短回复，Bespoke-MiniCheck-7B 每次读入最多 32K token 的来源块。HHEM-2.1-Open 是面向检索增强生成的幻觉检测器，不设输入长度上限，一次读入整篇来源；它对摘要判得偏松，且部分训练数据是 RAGTruth 的训练集，可能使它在网页中的 RAGTruth 目标句上占优。SummaC-Conv 要对来源句和摘要句两两打分。Qwen3.5-9B 的分数是它回复中答案 token 上“是”对“否”的 log-odds。由于 API 不返回 token 概率，Claude Sonnet 5.5 的分数是它在同一回复中、与是/否答案一起给出的每个陈述的一致概率（0--100）；只用是/否答案时，它的 AUROC 就等于阈值 0.5 下的 BAcc（73.4），用给出的概率后升至 81.6。没有分数的目标句见附录表~\ref{tab:coverage}。

<<TAB_OVERALL>>

<<FIG_QL>>

% ---------------------------------------------------------------------
\subsection{相同长度下的体裁差距}
\label{sec:r-gaps}

各体裁的来源长度差别很大，没有一个长度能容纳全部八个体裁：网页和对话几乎没有 512 token 以上的来源，论文和报告几乎没有 1K 以下的来源。因此表~\ref{tab:grid}~按行比较体裁：按来源的 token 长度把每条目标句分入六个长度档（$\le$512、0.5--1K、1--2K、2--4K、4--8K、$>$8K），表中每一行是一个长度档，沿一行读就是在相同长度下比较各体裁。一个体裁在某长度档有至少 100 条目标句、两类各至少 20 条，并且同一行还有其他体裁时，该格子才填值；填值的 22 个格子共含 42{,}141 条中的 41{,}483 条，每一行有二到四个体裁。表中给出各核验器的中位数，以及覆盖整个池子的三个核验器：最准确的（Claude Sonnet 5.5）、最准确的本地核验器（Qwen3.5-9B）和最便宜的（ROUGE-L）。每个核验器的结果见附录表~\ref{tab:grid-bacc-all}~和表~\ref{tab:grid-e-all}。

<<TAB_GRID>>

表~\ref{tab:bacc}~和表~\ref{tab:eff}~按核验器汇总这些行。一个体裁的值是它各填值格子的不加权平均（$E$ 用几何平均），使每个长度档的权重相同；差距是这个值减去同一行中其他体裁格子的平均（$E$ 用比值），区间来自对来源的 bootstrap 重采样，$\uparrow$/$\downarrow$ 表示区间不含 0。这两张表的前两行给出每个体裁参与比较的长度范围和目标句数。例如，叙事填在 0.5--1K 和 4--8K 两行：前一行与新闻、会议和访谈比较，后一行与新闻、论文和报告比较。每一行内长度固定，但各体裁所在的行不同：网页和对话只在第一行，报告只在 2K 以上的行。图~\ref{fig:errors}~显示错误朝哪个方向变化；AUROC 见附录表~\ref{tab:auroc}，不控制长度的比较见附录表~\ref{tab:raw}。

<<TAB_BACC>>

<<TAB_EFF>>

<<FIG_ERR>>

% ---------------------------------------------------------------------
\subsection{摘要与有依据问答}
\label{sec:r-task}

有依据问答的目标句全部在网页中，其余都是摘要，因此网页与其他体裁在任务上也不同。表~\ref{tab:task}~比较两种任务；附录表~\ref{tab:summ-ref}~只以摘要体裁为参照重新计算体裁差距。问答的来源都很短，因此不比较两种任务的效率。

<<TAB_TASK>>

% ---------------------------------------------------------------------
\subsection{来源长度}
\label{sec:r-length}

表~\ref{tab:length}~沿用表~\ref{tab:grid}~的布局，给出区分能力（AUROC）和效率（$E$）：一行是在相同长度下比较各体裁，一列是追踪一个体裁随来源变长的变化（FNR 和 FPR 见附录表~\ref{tab:cells}）。2K token 以上的新闻来源全部来自 DiverseSumm 的多文档集合，因此长新闻的格子描述的是这个数据集。

<<TAB_LENGTH>>

% ---------------------------------------------------------------------
\subsection{排名}
\label{sec:r-rank}

图~\ref{fig:rank}~追踪每个核验器从自然分布到各体裁（相同长度下）的名次。

<<FIG_RANK>>

% ---------------------------------------------------------------------
\subsection{发现与 RQ1 的答案}
\label{sec:r-answer}

\textbf{发现 1：}\emph{在自然分布上，本地核验器的 BAcc 相差 14 个点，时延却相差 173 倍；最准确的本地核验器并不是效率最高的。}Claude Sonnet 5.5 的 BAcc（74.3）和 AUROC（81.6）最高，Qwen3.5-9B 紧随其后（73.1，区间相互重叠），其次是 Bespoke-MiniCheck-7B（71.9）和 FactCG（69.8）。ROUGE-L 效率最高（$E = 2.93$），因为它快得多，尽管质量低于平均；Qwen3.5-9B（$1.72$）、Bespoke-MiniCheck-7B（$1.66$）、FactCG（$1.61$）和 AlignScore-large（$1.60$）是又准又高效的核验器，区间相互重叠。InFusE 和 SummaC-Conv 不到池平均水平的三分之一，因为它们的设计成倍增加了 NLI 调用次数。

\textbf{发现 2：}\emph{在相同来源长度下，在其他体裁上测得的质量在论文、网页、对话、新闻、访谈和叙事上仍不成立，且都伴随区分能力的丧失；没有统一失效体裁。}论文和网页上 10 个核验器中有 5 个 BAcc 显著下降，对话上有 4 个，新闻、访谈和叙事上各有 3 个，这 23 个下降的 AUROC 也全部显著下降。最准确的两个本地核验器 Qwen3.5-9B 和 Bespoke-MiniCheck-7B 在论文和网页上都下降。下降最大的是 Bespoke-MiniCheck-7B 在论文上（$-13.2$），Claude Sonnet 5.5 在网页（$-12.3$）和论文（$-10.4$）上，Qwen3.5-9B 在论文上（$-10.1$），HHEM-2.1-Open 在对话上（$-10.0$）。会议上没有核验器下降。报告上有 8 个核验器上升，原因是在报告的长度档内，参照主要是 DiverseSumm 的长新闻，而长新闻接近随机。

\textbf{发现 3：}\emph{按混合数据调好的同一个阈值，在不同体裁上朝相反方向出错，相同长度下也是如此。}在网页和叙事上核验器变得更严（FNR 中位数 $+28.6$ 和 $+16.4$ 个点，FPR $-21.8$ 和 $-15.9$）；在论文上变得更松（FPR $+22.1$），在新闻和访谈上略微变松（FPR $+4.5$）。

\textbf{发现 4：}\emph{体裁之间的效率差距大部分来自来源长度。}不控制长度时，一个体裁的 $E$ 是其他体裁的 0.21 倍（叙事）到 2.7 倍（网页）；在相同长度下，论文、访谈、新闻、对话和叙事上的比值中位数为 0.58 到 0.85，网页为 1.05，会议为 1.73。

\textbf{发现 5：}\emph{核验器对有依据问答判得严、对摘要判得松；表面上的体裁差距有一部分是与问答的对比。}问答并不比摘要难（平均 AUROC 71.1 对 70.4，平均 BAcc 64.6 对 65.1），但在问答上核验器拒绝大量受支持的回答（FNR 中位数 54\% 对 19\%），在摘要上接受大量不受支持的句子（FPR 42\% 对 15\%）。只以摘要体裁为参照时，对话上显著下降的核验器从 5 个变为 2 个，会议从 2 个变为 0 个，而论文仍有 7 个，叙事仍有 6 个。

\textbf{发现 6：}\emph{论文在每个长度上都难且判得偏松，最长的来源接近随机。}论文在它的所有长度档上 BAcc 中位数只有 58 到 61，FPR 为 68\% 到 71\%。DiverseSumm 的长新闻在 4K token 以上 AUROC 为 56.8 和 55.9，而同样长度的报告为 73.5 和 83.1；4--8K 的叙事（63.9）落在其他长体裁的范围之内。4K token 以上的新闻和 4--8K 的叙事 $E$ 只有 0.05 到 0.18。

\textbf{发现 7：}\emph{混合基准上测得的核验器排名，在相同长度下于论文、网页和报告上反转；总体效率最高的核验器只在三个体裁上排第一。}在论文上，Qwen3.5-9B 第一，Claude Sonnet 5.5 第二，AlignScore-large 第三，InFusE 第四，FactCG 第六，显著落到 AlignScore-large 和 InFusE 之后；在网页上，HHEM-2.1-Open 排第二，显著超过 AlignScore-large 和 FactCG；在新闻上，Qwen3.5-9B 显著领先 Claude Sonnet 5.5。按 $E$ 排名，ROUGE-L 只在论文、网页和访谈上保持第一；Qwen3.5-9B 在新闻、报告和叙事上排第一，Bespoke-MiniCheck-7B 在会议上排第一，FactCG 在对话上排第一。

\textbf{RQ1 的答案。}核验器效率不能跨体裁迁移。在相同来源长度下，混合基准上的分数仍不能说明核验器在某个体裁上的表现，也不能说明它朝哪个方向出错（发现 2、3）；长度解释了大部分效率差距，但解释不了质量差距（发现 4、6）；网页和对话的差距有一部分来自任务，但只在摘要之间比较时论文和叙事仍然难（发现 5）；混合基准选出的核验器并不是在每个体裁上都是正确的选择（发现 7）。会议是唯一一个没有核验器 BAcc 下降、排名也保持不变的体裁。哪些体裁可以互相替代由 RQ3 刻画，效率为什么在其他体裁上失效由 RQ2 研究。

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

\clearpage
\appendix
\section{RQ1 补充结果}
\label{app:rq1}

<<TAB_GRID_BACC_ALL>>

<<TAB_GRID_E_ALL>>

<<TAB_AUROC>>

<<TAB_CELLS>>

<<TAB_RAW>>

<<TAB_SUMM_REF>>

<<TAB_COVERAGE>>

\end{document}
"""

CAP = {
 "en": dict(
  overall="Overall performance on the natural distribution, one configuration per method. AUROC, BAcc, FNR and FPR $\\times 100$; BAcc and $E$ with 95\\% intervals. Bold: best; underlined: second. Qwen3.5-9B: log-odds at the answer token as score. Claude Sonnet 5.5: stated probability as score; no comparable latency.",
  ql="BAcc against latency for the local verifiers; dashed: Pareto frontier.",
  grid="BAcc ($\\times 100$) by source length (rows) and genre (columns); each row compares genres at the same length. Empty: fewer than 100 targets or 20 of a class in that bin. Bold: best in the row; underlined: second.",
  grid_bacc_all="BAcc ($\\times 100$) by source length and genre for every verifier; layout as in Table~\\ref{tab:grid}.",
  grid_bacc_all2="Table~\\ref{tab:grid-bacc-all} continued.",
  grid_e_all="$E$ by source length and genre for every local verifier ($E = 1$: pool average); layout as in Table~\\ref{tab:grid}.",
  grid_e_all2="Table~\\ref{tab:grid-e-all} continued.",
  bacc="BAcc ($\\times 100$) at equal source length, averaged over the rows of Table~\\ref{tab:grid}; the first two rows give the token range and the targets each genre is compared on. $\\uparrow$/$\\downarrow$: significantly higher/lower than the other genres in the same length bins. Bold: best; underlined: second.",
  eff="$E$ at equal source length ($E = 1$: pool average); first two rows as in Table~\\ref{tab:bacc}. $\\uparrow$/$\\downarrow$: significantly higher/lower than the other genres in the same length bins. Bold: best; underlined: second.",
  err="Change in FNR and FPR at equal source length against the other genres in the same bins: median over verifiers, bars show the interquartile range. FNR up: stricter; FPR up: more lenient.",
  task="Summarization against grounded QA ($\\times 100$). Bold: best; underlined: second.",
  length="AUROC ($\\times 100$, median over verifiers) and $E$ (geometric mean over local verifiers) by source length and genre; layout as in Table~\\ref{tab:grid}. Bold: best in the row; underlined: second.",
  rk="Rank of each verifier by BAcc (top) and by $E$ (bottom) on the natural distribution and in each genre at equal length.",
  auroc="AUROC ($\\times 100$) at equal source length; notation as in Table~\\ref{tab:bacc}.",
  cells="FNR and FPR ($\\times 100$, median over verifiers) by source length and genre; layout as in Table~\\ref{tab:grid}. Bold: lowest in the row; underlined: second.",
  raw="BAcc ($\\times 100$) in each genre without length control; arrows against all other genres.",
  summ_ref="Verifiers whose BAcc falls significantly in each genre (without length control), against all other genres and against summarization genres only.",
  coverage="Verifiers with unscored targets: share of targets scored (\\%), BAcc with failures counted as wrong in parentheses."),
 "zh": dict(
  overall="自然分布上的总体表现，每种方法取一个配置。AUROC、BAcc、FNR、FPR 均 $\\times 100$；BAcc 和 $E$ 附 95\\% 区间。粗体：最好；下划线：第二。Qwen3.5-9B：以答案 token 上的 log-odds 为分数。Claude Sonnet 5.5：以其给出的概率为分数；时延不可比。",
  ql="本地核验器的 BAcc 与时延；虚线：帕累托前沿。",
  grid="按来源长度（行）和体裁（列）的 BAcc（$\\times 100$）；每一行是在相同长度下比较各体裁。空格：该长度档目标句不足 100 条或某一类不足 20 条。粗体：行内最好；下划线：第二。",
  grid_bacc_all="每个核验器按来源长度和体裁的 BAcc（$\\times 100$），布局同表~\\ref{tab:grid}。",
  grid_bacc_all2="表~\\ref{tab:grid-bacc-all}~续。",
  grid_e_all="每个本地核验器按来源长度和体裁的 $E$（$E = 1$ 为池平均），布局同表~\\ref{tab:grid}。",
  grid_e_all2="表~\\ref{tab:grid-e-all}~续。",
  bacc="相同来源长度下的 BAcc（$\\times 100$），即表~\\ref{tab:grid}~各行的平均；前两行为每个体裁参与比较的长度范围和目标句数。$\\uparrow$/$\\downarrow$：显著高于/低于同一长度档内的其他体裁。粗体：最好；下划线：第二。",
  eff="相同来源长度下的 $E$（$E = 1$ 为池平均）；前两行同表~\\ref{tab:bacc}。$\\uparrow$/$\\downarrow$：显著高于/低于同一长度档内的其他体裁。粗体：最好；下划线：第二。",
  err="相同来源长度下 FNR 和 FPR 相对同一长度档内其他体裁的变化：各核验器的中位数，误差线为四分位距。FNR 升高：更严；FPR 升高：更松。",
  task="摘要与有依据问答的对比（$\\times 100$）。粗体：最好；下划线：第二。",
  length="按来源长度和体裁的 AUROC（$\\times 100$，各核验器的中位数）和 $E$（本地核验器的几何平均），布局同表~\\ref{tab:grid}。粗体：行内最好；下划线：第二。",
  rk="每个核验器在自然分布和各体裁（相同长度下）上按 BAcc（上）和按 $E$（下）的名次。",
  auroc="相同来源长度下的 AUROC（$\\times 100$），记号同表~\\ref{tab:bacc}。",
  cells="按来源长度和体裁的 FNR 和 FPR（$\\times 100$，各核验器的中位数），布局同表~\\ref{tab:grid}。粗体：行内最低；下划线：第二。",
  raw="不控制长度时各体裁上的 BAcc（$\\times 100$）；箭头相对其他所有体裁。",
  summ_ref="各体裁上 BAcc 显著下降的核验器数（不控制长度），分别以全部其他体裁和仅摘要体裁为参照。",
  coverage="有失败条目的核验器：有分数的目标句比例（\\%），括号内为把失败计为错误时的 BAcc。")}

for lang, path, body in [("en", EN, EN_BODY), ("zh", ZH, ZH_BODY)]:
    cp = CAP[lang]
    LOCAL = [n for n in ROWS if c[c.verifier == n].E.notna().any()]
    agl = lambda m: grid_panels(lang, m, pc, [])[0][0]
    cells_tab = tab_grid(lang, [("FNR, " + agl("fnr").lower() if lang == "en" else "FNR，" + agl("fnr"), "fnr", pc, None),
                                ("FPR, " + agl("fpr").lower() if lang == "en" else "FPR，" + agl("fpr"), "fpr", pc, None)])
    len_tab = tab_grid(lang, [("AUROC, " + agl("auroc").lower() if lang == "en" else "AUROC，" + agl("auroc"), "auroc", pc, None),
                              ("$E$, " + grid_panels(lang, "E", e2, [])[0][0].lower() if lang == "en" else "$E$，" + grid_panels(lang, "E", e2, [])[0][0], "E", e2, None)])
    rep = {"<<TAB_OVERALL>>": table(tab_overall(lang), cp["overall"], "tab:overall"),
           "<<FIG_QL>>": fig("figures/rq1_quality_latency.pdf", "0.6\\linewidth", cp["ql"], "fig:quality-latency"),
           "<<TAB_GRID>>": table(tab_grid(lang, grid_panels(lang, "bacc", pc, ["Claude Sonnet 5.5", "Qwen3.5-9B", "ROUGE-L"])), cp["grid"], "tab:grid", r"\footnotesize"),
           "<<TAB_GRID_BACC_ALL>>": table(tab_grid(lang, grid_panels(lang, "bacc", pc, ROWS[:5], False)), cp["grid_bacc_all"], "tab:grid-bacc-all", r"\scriptsize", "3pt")
                                    + "\n\n" + table(tab_grid(lang, grid_panels(lang, "bacc", pc, ROWS[5:], False)), cp["grid_bacc_all2"], "tab:grid-bacc-all2", r"\scriptsize", "3pt"),
           "<<TAB_GRID_E_ALL>>": table(tab_grid(lang, grid_panels(lang, "E", e2, LOCAL[:5], False)), cp["grid_e_all"], "tab:grid-e-all", r"\scriptsize", "3pt")
                                 + "\n\n" + table(tab_grid(lang, grid_panels(lang, "E", e2, LOCAL[5:], False)), cp["grid_e_all2"], "tab:grid-e-all2", r"\scriptsize", "3pt"),
           "<<TAB_BACC>>": table(tab_by_genre(lang, L, "bacc", pc, ranges=True), cp["bacc"], "tab:bacc", r"\footnotesize"),
           "<<TAB_EFF>>": table(tab_by_genre(lang, L, "E", e2, ranges=True), cp["eff"], "tab:eff", r"\footnotesize"),
           "<<FIG_ERR>>": fig("figures/rq1_error_direction.pdf", "\\linewidth", cp["err"], "fig:errors"),
           "<<TAB_TASK>>": table(tab_task(lang), cp["task"], "tab:task"),
           "<<TAB_LENGTH>>": table(len_tab, cp["length"], "tab:length", r"\footnotesize"),
           "<<FIG_RANK>>": fig("figures/rq1_rank_changes.pdf", "\\linewidth", cp["rk"], "fig:rank"),
           "<<TAB_AUROC>>": table(tab_by_genre(lang, L, "auroc", pc, ranges=True), cp["auroc"], "tab:auroc", r"\footnotesize"),
           "<<TAB_CELLS>>": table(cells_tab, cp["cells"], "tab:cells", r"\footnotesize"),
           "<<TAB_RAW>>": table(tab_by_genre(lang, g, "bacc", pc), cp["raw"], "tab:raw", r"\footnotesize"),
           "<<TAB_SUMM_REF>>": table(tab_summ_ref(lang), cp["summ_ref"], "tab:summ-ref"),
           "<<TAB_COVERAGE>>": table(tab_coverage(lang), cp["coverage"], "tab:coverage")}
    for k, v in rep.items():
        body = body.replace(k, v)
    src = open(path).read()
    a = src.index("% =====================================================================\n\\section{")
    open(path, "w").write(src[:a] + body)
print("built")

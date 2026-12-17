"""Tables for RQ1 genres at equal length (analysis v14): summary per genre and raw values genre (mixed)."""
import sys
from pathlib import Path
import pandas as pd

A, OUT = Path(sys.argv[1]), Path(sys.argv[2])
G = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GN = ["News", "Papers", "Reports", "Web", "Meetings", "Interviews", "Dialogue", "Narrative"]
GH = ["News", "Papers", "Reports", "Web", "Meet.", "Interv.", "Dial.", "Narr."]
GROUPS = [("Fine-tuned checkers", ["SummaC-Conv", "InFusE", "AlignScore-large", "Bespoke-MiniCheck-7B", "FactCG",
                                   "FactCC, chunked", "HHEM-2.1-Open"]),
          ("Prompted LLM judges", ["Qwen3.5-9B", "Claude Sonnet 5.5"]), ("Lexical baseline", ["ROUGE-L"])]
SHOW = {"FactCC, chunked": "FactCC"}
TOKR = {"news": r"$\le$2K\\$>$4K", "papers": "1--8K", "reports": r"$>$2K", "web": r"$\le$0.5K", "meetings": r"$\le$4K",
        "interviews": "0.5--4K", "dialogue": r"$\le$0.5K", "narrative": r"0.5--1K\\4--8K"}
lv = pd.read_csv(A / "lm_values.csv")
ls = pd.read_csv(A / "lm_summary.csv").set_index(["genre", "metric"])
NCOL = 1 + len(G)
sgn = lambda v, nd=1: ("$+$" if v > 0 else ("$-$" if v < 0 else "")) + f"{abs(v):.{nd}f}"


def head():
    s = ls.xs("auroc", level="metric")
    return [r"\toprule", r"\textbf{Verifier} & " + " & ".join(r"\textbf{%s}" % x for x in GH) + r" \\",
            r"\emph{\scriptsize Tokens compared} & " + " & ".join(
                r"{\scriptsize\begin{tabular}[t]{@{}c@{}}%s\end{tabular}}" % TOKR[g] for g in G) + r" \\",
            r"\emph{\scriptsize Targets} & " + " & ".join(r"{\scriptsize %.1fK}" % (s.loc[g, "targets"] / 1000) for g in G) + r" \\",
            r"\midrule"]


def raw_table(metric, label, caption):
    L = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}l " + "r" * len(G) + r"@{}}"] + head()
    for gname, vs in GROUPS:
        L.append(r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (NCOL, gname))
        for v in vs:
            x = lv[(lv.verifier == v) & (lv.metric == metric)].set_index("genre")
            if x.empty:
                continue
            cells = []
            for g in G:
                r = x.loc[g]
                mk = (r"$^{\uparrow}$" if r.d > 0 else r"$^{\downarrow}$") if r.d_sig else r"\phantom{$^{\uparrow}$}"
                cells.append(f"{r.genre_value:.1f}{mk}\\,{{\\scriptsize\\color{{gray}}{r.mixed_value:.1f}}}")
            L.append(f"{SHOW.get(v, v)} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\caption{%s}" % caption, r"\label{%s}" % label, r"\end{table}", ""]
    return "\n".join(L)


CT = (r"Each cell: the verifier's value on the genre, then in grey its value on the mixed benchmark (all genres) "
      r"with the same length distribution. $^{\uparrow}$/$^{\downarrow}$: the genre's value is significantly higher/lower "
      r"(95\% bootstrap interval of the difference excludes zero).")
out = [raw_table("auroc", "tab:r-auroc", r"AUROC ($\times 100$, $\uparrow$ better) by genre at equal source length. " + CT),
       raw_table("bacc", "tab:r-bacc", r"BAcc ($\times 100$, $\uparrow$ better) by genre at equal source length. " + CT),
       raw_table("fnr", "tab:r-fnr", r"FNR ($\times 100$, $\downarrow$ better; higher: stricter) by genre at equal source length. " + CT),
       raw_table("fpr", "tab:r-fpr", r"FPR ($\times 100$, $\downarrow$ better; higher: more lenient) by genre at equal source length. " + CT)]

# time per target, genre (mixed), plus ratio per 1K tokens
L = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}l " + "r" * len(G) + r"@{}}"] + head()
tv = lv[(lv.metric == "auroc") & lv.genre_ms_per_target.notna()]
for gname, vs in GROUPS:
    vs = [v for v in vs if v != "Claude Sonnet 5.5"]
    L.append(r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (NCOL, gname))
    for v in vs:
        x = tv[tv.verifier == v].set_index("genre")
        L.append(f"{SHOW.get(v, v)} & " + " & ".join(
            f"{x.loc[g, 'genre_ms_per_target']:,.0f}\\,{{\\scriptsize\\color{{gray}}{x.loc[g, 'mixed_ms_per_target']:,.0f}}}" for g in G) + r" \\")
    L.append(r"\midrule")
L.append(r"\emph{Time per 1K tokens, genre/mixed} & " + " & ".join(
    f"{tv[tv.genre == g].time_ratio.median():.2f}" for g in G) + r" \\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Latency (ms per target, $\downarrow$ better) by genre at equal source length: the genre, then in grey the mixed "
      r"benchmark with the same length distribution. Last row: median over the 9 local verifiers of the genre's time per 1K source "
      r"tokens divided by that of the mixed benchmark (1: same speed per token). Claude Sonnet 5.5 is called through an API and has "
      r"no comparable latency.}", r"\label{tab:r-time}", r"\end{table}", ""]
out.append("\n".join(L))

# summary per genre
L = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}",
     r"\begin{tabular}{@{}l r l c c c l c c c c@{}}", r"\toprule",
     r" & & \multicolumn{4}{c}{\textbf{AUROC}} & \multicolumn{4}{c}{\textbf{BAcc}} & \\",
     r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
     r"\textbf{Genre} & \textbf{Targets} & \textbf{Shift} & \textbf{Slope} & $\boldsymbol{\tau}$ & \textbf{$\downarrow$/$\uparrow$} & "
     r"\textbf{Shift} & \textbf{Slope} & $\boldsymbol{\tau}$ & \textbf{$\downarrow$/$\uparrow$} & \textbf{Time} \\", r"\midrule"]
for g, gn in zip(G, GN):
    row = [gn, f"{ls.loc[(g, 'auroc'), 'targets'] / 1000:.1f}K"]
    for m in ["auroc", "bacc"]:
        s = ls.loc[(g, m)]
        sh = sgn(s.mean_shift) + (r"$^*$" if s.mean_shift_sig else r"\phantom{$^*$}")
        row += [sh + r"\,{\scriptsize[%s, %s]}" % (sgn(s.mean_shift_lo), sgn(s.mean_shift_hi)),
                f"{s.slope:.2f}", f"{s.tau:.2f}" + (f" ({int(s.reversals)})" if s.reversals else r"\phantom{ (0)}"),
                f"{int(s.n_down)}/{int(s.n_up)}"]
    row.append(f"{lv[(lv.metric == 'auroc') & (lv.genre == g)].time_ratio.median():.2f}")
    L.append(" & ".join(row) + r" \\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Genres against the mixed benchmark with the same length distribution, over the 10 verifiers "
      r"(Figure~\ref{fig:lm-auroc}). Shift: mean over verifiers of genre value minus mixed value ($\times 100$), with 95\% "
      r"interval; $^*$: interval excludes zero. Slope: slope of the genre values on the mixed values across verifiers (1: gaps "
      r"between verifiers kept; below 1: narrowed; above 1: widened). $\tau$: Kendall $\tau$ between the two orderings of the "
      r"verifiers, with the number of significantly reversed pairs in parentheses. $\downarrow$/$\uparrow$: verifiers "
      r"significantly lower/higher on the genre. Time: median over the 9 local verifiers of the time per 1K source tokens on the "
      r"genre divided by that on the mixed benchmark.}", r"\label{tab:lm-summary}", r"\end{table}", ""]
out.insert(0, "\n".join(L))
OUT.write_text("\n".join(out))
print("->", OUT)

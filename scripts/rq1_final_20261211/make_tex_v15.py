"""Tables for RQ1 genres on the natural distribution (analysis v15)."""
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
SHORT = {"Claude Sonnet 5.5": "Claude", "Qwen3.5-9B": "Qwen", "Bespoke-MiniCheck-7B": "Bespoke"}
lv = pd.read_csv(A / "nat_values.csv")
ls = pd.read_csv(A / "nat_summary.csv").set_index(["genre", "metric"])
NC = 2 + len(G)
sgn = lambda v: ("$+$" if v > 0 else ("$-$" if v < 0 else "")) + f"{abs(v):.1f}"


def head(first):
    s = ls.xs("auroc", level="metric")
    return [r"\toprule", r"\textbf{Verifier} & \textbf{%s} & " % first + " & ".join(r"\textbf{%s}" % x for x in GH) + r" \\",
            r"\emph{\scriptsize Targets} & {\scriptsize %.1fK} & " % (len_all / 1000) + " & ".join(
                r"{\scriptsize %.1fK}" % (s.loc[g, "targets"] / 1000) for g in G) + r" \\", r"\midrule"]


len_all = int(ls.xs("auroc", level="metric").targets.sum())


def raw_table(metric, label, caption):
    L = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}l r " + "r" * len(G) + r"@{}}"] + head("All")
    for gname, vs in GROUPS:
        L.append(r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (NC, gname))
        for v in vs:
            x = lv[(lv.verifier == v) & (lv.metric == metric)].set_index("genre")
            if x.empty:
                continue
            cells = []
            for g in G:
                r = x.loc[g]
                mk = (r"$^{\uparrow}$" if r.d > 0 else r"$^{\downarrow}$") if r.d_sig else r"\phantom{$^{\uparrow}$}"
                cells.append(f"{r.genre_value:.1f}{mk}")
            L.append(f"{SHOW.get(v, v)} & {x.overall_value.iloc[0]:.1f} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\caption{%s}" % caption, r"\label{%s}" % label, r"\end{table}", ""]
    return "\n".join(L)


CT = (r"All: the verifier's value on all genres together (as in Table~\ref{tab:overall}); genre columns: its value on all "
      r"targets of the genre. $^{\uparrow}$/$^{\downarrow}$: significantly higher/lower than on all genres (95\% bootstrap "
      r"interval of the difference excludes zero).")
out = [raw_table("auroc", "tab:n-auroc", r"AUROC ($\times 100$, $\uparrow$ better) by genre on the natural distribution. " + CT),
       raw_table("bacc", "tab:n-bacc", r"BAcc ($\times 100$, $\uparrow$ better) by genre on the natural distribution. " + CT),
       raw_table("fnr", "tab:n-fnr", r"FNR ($\times 100$, $\downarrow$ better; higher: stricter) by genre on the natural distribution. " + CT),
       raw_table("fpr", "tab:n-fpr", r"FPR ($\times 100$, $\downarrow$ better; higher: more lenient) by genre on the natural distribution. " + CT)]

L = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
     r"\begin{tabular}{@{}l r " + "r" * len(G) + r"@{}}"] + head("All")
tv = lv[(lv.metric == "auroc") & lv.genre_ms_per_target.notna()]
for gname, vs in GROUPS:
    vs = [v for v in vs if v != "Claude Sonnet 5.5"]
    L.append(r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (NC, gname))
    for v in vs:
        x = tv[tv.verifier == v].set_index("genre")
        L.append(f"{SHOW.get(v, v)} & {x.overall_ms_per_target.iloc[0]:,.0f} & " + " & ".join(
            f"{x.loc[g, 'genre_ms_per_target']:,.0f}" for g in G) + r" \\")
    L.append(r"\midrule")
L.append(r"\emph{Median ratio to All} & & " + " & ".join(f"{tv[tv.genre == g].time_ratio.median():.2f}" for g in G) + r" \\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Latency (ms per target, $\downarrow$ better) by genre on the natural distribution. All: on all genres together. "
      r"Last row: median over the 9 local verifiers of the genre's latency divided by that on all genres. Claude Sonnet 5.5 is "
      r"called through an API and has no comparable latency.}", r"\label{tab:n-time}", r"\end{table}", ""]
out.append("\n".join(L))

# summary per genre
L = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
     r"\begin{tabular}{@{}l r l c c l c c c@{}}", r"\toprule",
     r" & & \multicolumn{3}{c}{\textbf{AUROC}} & \multicolumn{3}{c}{\textbf{BAcc}} & \\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
     r"\textbf{Genre} & \textbf{Targets} & \textbf{Shift} & \textbf{Slope} & \textbf{$\downarrow$/$\uparrow$} & "
     r"\textbf{Shift} & \textbf{Slope} & \textbf{$\downarrow$/$\uparrow$} & \textbf{Latency} \\", r"\midrule"]
for g, gn in zip(G, GN):
    row = [gn, f"{ls.loc[(g, 'auroc'), 'targets'] / 1000:.1f}K"]
    for m in ["auroc", "bacc"]:
        s = ls.loc[(g, m)]
        sh = sgn(s.mean_shift) + (r"$^*$" if s.mean_shift_sig else r"\phantom{$^*$}")
        row += [sh + r"\,{\scriptsize[%s, %s]}" % (sgn(s.mean_shift_lo), sgn(s.mean_shift_hi)),
                f"{s.slope:.2f}\\,{{\\scriptsize[{s.slope_lo:.2f}, {s.slope_hi:.2f}]}}", f"{int(s.n_down)}/{int(s.n_up)}"]
    row.append(f"{tv[tv.genre == g].time_ratio.median():.2f}")
    L.append(" & ".join(row) + r" \\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Each genre against all genres together on the natural distribution, over the 10 verifiers "
      r"(Figures~\ref{fig:nat-auroc} and~\ref{fig:nat-bacc}). Shift: mean over verifiers of the genre value minus the value on "
      r"all genres ($\times 100$), with 95\% interval; $^*$: interval excludes zero. Slope: slope of the genre values on the "
      r"all-genre values across verifiers, with 95\% interval (1: gaps between verifiers kept; below 1: narrowed; above 1: "
      r"widened). $\downarrow$/$\uparrow$: verifiers significantly lower/higher on the genre. Latency: median over the 9 local "
      r"verifiers of the latency per target on the genre divided by that on all genres.}", r"\label{tab:n-summary}",
      r"\end{table}", ""]
summary = "\n".join(L)

# rankings
L = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
     r"\begin{tabular}{@{}l c c l c c l@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{\textbf{AUROC}} & \multicolumn{3}{c}{\textbf{BAcc}} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
     r"\textbf{Genre} & $\tau$ & \textbf{Rev.} & \textbf{First (ms)} & $\tau$ & \textbf{Rev.} & \textbf{First (ms)} \\", r"\midrule"]
fo = lambda s: SHORT.get(s.first_genre, s.first_genre) + (" (--)" if pd.isna(s.first_genre_ms) else f" ({s.first_genre_ms:,.0f})")
a0, b0 = ls.loc[("news", "auroc")], ls.loc[("news", "bacc")]
L.append(r"All genres & -- & -- & %s & -- & -- & %s \\" % (SHORT.get(a0.first_overall, a0.first_overall) + " (--)",
                                                          SHORT.get(b0.first_overall, b0.first_overall) + " (--)"))
L.append(r"\midrule")
for g, gn in zip(G, GN):
    a, b = ls.loc[(g, "auroc")], ls.loc[(g, "bacc")]
    L.append(f"{gn} & {a.tau:.2f} & {int(a.reversals)} & {fo(a)} & {b.tau:.2f} & {int(b.reversals)} & {fo(b)} \\\\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Rankings of the 10 verifiers in each genre on the natural distribution against the ranking on all genres: "
      r"Kendall $\tau$, number of significantly reversed pairs (Rev.) and the first verifier with its latency per target in that "
      r"genre. Claude: Claude Sonnet 5.5 (API, no comparable latency); Qwen: Qwen3.5-9B; Bespoke: Bespoke-MiniCheck-7B.}",
      r"\label{tab:n-rank}", r"\end{table}", ""]
OUT.write_text("\n".join([summary] + out + ["\n".join(L)]))
print("->", OUT)

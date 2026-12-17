"""Tables of compute return on the natural distribution (analysis v16b)."""
import sys
from pathlib import Path
import pandas as pd
A, OUT = Path(sys.argv[1]), Path(sys.argv[2])
G = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GH = ["News", "Papers", "Reports", "Web", "Meet.", "Interv.", "Dial.", "Narr."]
r = pd.read_csv(A / "compute_return_natural.csv")
PL = [("Qwen3.5 (2B, 4B, 9B)", "Qwen3.5: 2B $\\to$ 4B $\\to$ 9B"), ("AlignScore (base, large)", "AlignScore: base $\\to$ large"),
      ("MiniCheck (RoBERTa to 7B)", "MiniCheck: RoBERTa $\\to$ 7B")]
TL = PL[1:] + [("FactCC (whole, chunked)", "FactCC: whole $\\to$ chunked"), ("HHEM (1.0, 2.1)", "HHEM: 1.0 $\\to$ 2.1"),
           ("Across methods (9 local)", "Across the 9 local verifiers")]
sgn = lambda v: ("$+$" if v > 0 else ("$-$" if v < 0 else "")) + f"{abs(v):.1f}"


def cell(z):
    if pd.isna(z.slope):
        return "--"
    mk = ""
    if z.name != "all" and z.d_sig == True:
        mk = r"$^{\uparrow}$" if z.d > 0 else r"$^{\downarrow}$"
    return sgn(z.slope) + (mk or r"\phantom{$^{\uparrow}$}")


def table(m, label, mname):
    L = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{@{}l r " + "r" * len(G) + r"@{}}", r"\toprule",
         r"\textbf{Ladder} & \textbf{All} & " + " & ".join(r"\textbf{%s}" % x for x in GH) + r" \\", r"\midrule"]
    for axis, rows, head in [("params", PL, "Per doubling of parameters"), ("time", TL, "Per doubling of latency")]:
        L.append(r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (2 + len(G), head))
        for key, lab in rows:
            x = r[(r.axis == axis) & (r.ladder == key) & (r.metric == m)].set_index("setting")
            L.append(lab + " & " + " & ".join(cell(x.loc[s]) for s in ["all"] + G) + r" \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}",
          r"\caption{Compute return in %s on the natural distribution: points of %s ($\times 100$) gained per doubling of "
          r"parameters or of latency per target, from the cheapest to the most expensive configuration of a method (slope over its "
          r"configurations). All: on all genres together; genre columns: on all targets of the genre. "
          r"$^{\uparrow}$/$^{\downarrow}$: significantly higher/lower return than on all genres (95\%% bootstrap interval of the "
          r"difference excludes zero). --: the ladder costs less than 1.5 times more in that genre, so no extra compute is "
          r"spent. Parameters: as in the configuration table.}" % (mname, mname),
          r"\label{%s}" % label, r"\end{table}", ""]
    return "\n".join(L)


L = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
     r"\begin{tabular}{@{}l r " + "r" * len(G) + r"@{}}", r"\toprule",
     r"\textbf{Ladder} & \textbf{All} & " + " & ".join(r"\textbf{%s}" % x for x in GH) + r" \\", r"\midrule"]
for key, lab in TL:
    x = r[(r.axis == "time") & (r.ladder == key) & (r.metric == "auroc")].set_index("setting")
    L.append(lab + " & " + " & ".join(f"{x.loc[s, 'span']:.1f}" for s in ["all"] + G) + r" \\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Latency ratio between the most and the least expensive configuration of each ladder (for the 9 local "
      r"verifiers: slowest to fastest), on all genres and in each genre of the natural distribution.}",
      r"\label{tab:cr-span}", r"\end{table}", ""]
OUT.write_text("\n".join([table("auroc", "tab:cr-auroc", "AUROC"), table("bacc", "tab:cr-bacc", "BAcc"), "\n".join(L)]))
print("->", OUT)

"""Gap-to-frontier tables (analysis v17)."""
import sys
from pathlib import Path
import pandas as pd
A, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ST = ["all", "news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GH = ["All", "News", "Papers", "Reports", "Web", "Meet.", "Interv.", "Dial.", "Narr."]
r = pd.read_csv(A / "frontier_natural.csv")


def cell(z):
    v = f"{z.gap:.1f}"
    if z.on_frontier:
        v = r"\textbf{0}"
    mk = ""
    if z.name != "all" and z.d_sig == True:
        mk = r"$^{\uparrow}$" if z.d > 0 else r"$^{\downarrow}$"
    return v + (mk or r"\phantom{$^{\uparrow}$}")


T = []
for m, mn in [("auroc", "AUROC"), ("bacc", "BAcc")]:
    x = r[r.metric == m]
    vs = list(dict.fromkeys(x.verifier))
    L = [r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}",
         r"\begin{tabular}{@{}l " + "r" * len(ST) + r"@{}}", r"\toprule",
         r"\textbf{Verifier} & " + " & ".join(r"\textbf{%s}" % h for h in GH) + r" \\", r"\midrule"]
    for v in vs:
        y = x[x.verifier == v].set_index("setting")
        L.append(v + " & " + " & ".join(cell(y.loc[s]) for s in ST) + r" \\")
    L.append(r"\midrule")
    L.append(r"On the frontier & " + " & ".join(str(int(x[x.setting == s].on_frontier.sum())) for s in ST) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Gap to the quality--latency frontier in %s ($\times 100$) on the natural distribution: points of %s "
          r"the verifier loses against the best of the nine local verifiers that is at most as slow in the same setting. "
          r"\textbf{0}: on the frontier. $^{\uparrow}$/$^{\downarrow}$: gap significantly larger/smaller than on all genres "
          r"(95\%% bootstrap interval of the difference excludes zero). Lower is better.}" % (mn, mn),
          r"\label{tab:front-%s}" % m, r"\end{table}", ""]
    T.append("\n".join(L))
OUT.write_text("\n".join(T)); print("->", OUT)

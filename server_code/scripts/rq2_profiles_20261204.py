"""Genre information profiles from the RQ2 dimension table (2026-12-04). Read-only on inputs.

Analysis set = core set minus non-checkable targets. L1a/L2 use traced targets only. Groups: genre x source-length bin
(same bins as RQ1) x label (supported / unsupported), and genre x label over all bins. Per group: n, median and
quartiles of L1a share, I1 coverage (whole source and source set) and L2b span ratio, share of targets by L2a places
(1, 2, 3, 4+), median span ratio among targets with 2+ places.

Usage (project root): python3 scripts/rq2_profiles_20261204.py DIM_CSV OUT_DIR   (OUT_DIR must not exist)
"""
import sys
from pathlib import Path

import pandas as pd

DIM, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=False)
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
BINS = ["<=512", "512-1K", "1-2K", "2-4K", "4-8K", ">8K"]

d = pd.read_csv(DIM)
d = d[d.noncheckable == 0].copy()
d["label"] = d.faithful.map({1: "supported", 0: "unsupported"})
d["traced"] = d.L1a_share.notna()
q = lambda s, p: s.quantile(p) if s.notna().any() else float("nan")


def summarize(g):
    t = g[g.traced]
    multi = t[t.L2a_places >= 2]
    return pd.Series({
        "n": len(g), "n_traced": len(t), "traced_share": len(t) / len(g) if len(g) else float("nan"),
        "L1a_q25": q(t.L1a_share, .25), "L1a_med": q(t.L1a_share, .5), "L1a_q75": q(t.L1a_share, .75),
        "L2a_1": (t.L2a_places == 1).mean(), "L2a_2": (t.L2a_places == 2).mean(),
        "L2a_3": (t.L2a_places == 3).mean(), "L2a_4plus": (t.L2a_places >= 4).mean(),
        "L2b_mean": t.L2b_span_ratio.mean(), "L2b_med_multi": q(multi.L2b_span_ratio, .5), "n_multi": len(multi),
        "I1doc_q25": q(g.I1_cov_doc, .25), "I1doc_med": q(g.I1_cov_doc, .5), "I1doc_q75": q(g.I1_cov_doc, .75),
        "I1src_med": q(t.I1_cov_src, .5)})


cell = d.groupby(["genre", "src_bin", "label"]).apply(summarize).reset_index()
cell = cell[cell.n > 0]
cell["genre"] = pd.Categorical(cell.genre, GENRES); cell["src_bin"] = pd.Categorical(cell.src_bin, BINS)
cell = cell.sort_values(["genre", "src_bin", "label"])
cell.to_csv(OUT / "profile_genre_bin_label.csv", index=False)
gl = d.groupby(["genre", "label"]).apply(summarize).reset_index()
gl["genre"] = pd.Categorical(gl.genre, GENRES); gl = gl.sort_values(["genre", "label"])
gl.to_csv(OUT / "profile_genre_label.csv", index=False)
ga = d.groupby(["genre"]).apply(summarize).reset_index()
ga["genre"] = pd.Categorical(ga.genre, GENRES); ga = ga.sort_values("genre")
ga.to_csv(OUT / "profile_genre.csv", index=False)
print(ga.round(3).to_string(index=False))

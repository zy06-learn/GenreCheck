"""Main tracing run (Haiku 5.5) against the second run with Claude Sonnet 5.5 on the cross-genre sample (2026-12-13).

100 targets per genre (analysis set, fixed seed). Per genre and overall: target status agreement (Cohen's kappa),
facts per target, units per source set, unit precision / recall of the main run with Sonnet as reference (mean over
targets with both source sets non-empty), Spearman of the dimensions computed by the same code from each run, and
the AUROC of the located share of facts for the human label in each run (same targets).

Usage (project root): python3 scripts/tracing_agreement_xgenre_20261213.py OUT_DIR
"""
import json, sqlite3, sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
MAIN = Path("results/source_tracing_v51_20261116_full")
SON = Path("results/source_tracing_v51sonnet_20261213_xgenre")
DIM_MAIN = Path("results/rq2_dimensions_20261204/dimensions.csv")
DIM_SON = Path("results/tracing_validity_20261213_dims_sonnet_xgenre/dimensions.csv")
IDS = Path("results/source_tracing_v51sonnet_20261213_xgenre_ids.txt")
TARGETS = Path("results/rq1_natural_20261203/targets.csv")
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
rng = np.random.default_rng(20261213)


def ann(run):
    con = sqlite3.connect(run / "run.sqlite")
    return {s: json.loads(r) for s, r in con.execute("select sample_id, result from annotations")}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean(); pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def auroc(s, yy):
    s, yy = np.asarray(s, float), np.asarray(yy, int)
    r = pd.Series(s).rank().values; n1, n0 = (yy == 1).sum(), (yy == 0).sum()
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) * 100 if n1 and n0 else float("nan")


def ci(v):
    v = np.asarray(v, float)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
    return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def rho(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


A, S = ann(MAIN), ann(SON)
ids = [l.strip() for l in open(IDS) if l.strip()]
T = pd.read_csv(TARGETS, usecols=["id", "genre", "faithful"]).set_index("id")
rows = []
for i in ids:
    a, s = A[i], S[i]
    sa, ss = set(a.get("source_set") or []), set(s.get("source_set") or [])
    tp = len(sa & ss)
    def loc(x):
        return (x.get("n_located") or 0) / x["n_facts"] if x.get("n_facts") else np.nan
    rows.append({"id": i, "genre": T.at[i, "genre"], "faithful": int(T.at[i, "faithful"]),
                 "st_m": a.get("status"), "st_s": s.get("status"), "facts_m": a.get("n_facts") or 0,
                 "facts_s": s.get("n_facts") or 0, "n_m": len(sa), "n_s": len(ss),
                 "p": tp / len(sa) if sa and ss else np.nan, "r": tp / len(ss) if sa and ss else np.nan,
                 "loc_m": loc(a), "loc_s": loc(s)})
R = pd.DataFrame(rows)
D = pd.read_csv(DIM_MAIN).merge(pd.read_csv(DIM_SON), on="id", suffixes=("_m", "_s"))
R = R.merge(D[["id"] + [f"{c}_{k}" for c in ["L1a_share", "L2b_span_ratio", "I1_cov_src"] for k in "ms"]],
            on="id", how="left")
R.to_csv(OUT / "pairs.csv", index=False)

out = []
for g in ["all"] + GENRES:
    x = R if g == "all" else R[R.genre == g]
    both = x[x.p.notna()]
    o = {"set": g, "n": len(x), "status_agree": float((x.st_m == x.st_s).mean()), "status_kappa": kappa(x.st_m, x.st_s),
         "facts_m": float(x.facts_m.mean()), "facts_s": float(x.facts_s.mean()), "both_traced": len(both),
         "units_m": float(both.n_m.mean()), "units_s": float(both.n_s.mean()),
         "p": ci(both.p), "r": ci(both.r)}
    for c in ["L1a_share", "L2b_span_ratio", "I1_cov_src"]:
        k = x[[f"{c}_m", f"{c}_s"]].dropna()
        o[f"rho_{c}"] = rho(k.iloc[:, 0], k.iloc[:, 1]) if len(k) >= 10 else None
        o[f"n_{c}"] = len(k)
    for k in ("m", "s"):
        y = x[x[f"loc_{k}"].notna()]
        o[f"auroc_loc_{k}"] = auroc(y[f"loc_{k}"], y.faithful)
    out.append(o)
P = pd.DataFrame(out)
P.to_csv(OUT / "by_genre.csv", index=False)
(OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float))
pd.set_option("display.width", 250)
print(P[["set", "n", "status_agree", "status_kappa", "facts_m", "facts_s", "units_m", "units_s",
         "rho_L1a_share", "rho_L2b_span_ratio", "rho_I1_cov_src", "auroc_loc_m", "auroc_loc_s"]].round(3).to_string())
print(P[["set", "p", "r"]].to_string())

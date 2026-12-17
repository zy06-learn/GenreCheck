"""Validity checks of the source tracing (2026-12-13). CPU only, read-only on all inputs, no API.

  1 controls       planted control items (known units and stance) passed by the main run (Haiku 5.5, v5.1) and by
                   the second run of the same pipeline with Claude Sonnet 5.5 (ScreenEval + controls)
  2 agreement      main run vs Sonnet run on the targets both traced: target status (Cohen's kappa), source-set units
                   (precision / recall / F1 of the main run against Sonnet, micro and per-target mean; Jaccard), and
                   the dimensions computed from each run by the same code (Spearman; L1 tertile and L2 class agreement
                   with kappa)
  3 convergent     the tracing never sees the human label; the share of facts it locates should still be higher on
                   supported targets: AUROC of located share and of status traced for the human label, per genre

Usage (project root):
  python3 scripts/tracing_validity_20261213.py results/tracing_validity_20261213
  (expects results/tracing_validity_20261213_dims_sonnet/dimensions.csv made by
   scripts/rq2_dimensions_any_20261213.py from the Sonnet run)
"""
import json, sqlite3, sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
MAIN = Path("results/source_tracing_v51_20261116_full")
SON = Path("results/source_tracing_v51sonnet_20261116_screeneval")
DIM_MAIN = Path("results/rq2_dimensions_20261204/dimensions.csv")
DIM_SON = Path("results/tracing_validity_20261213_dims_sonnet/dimensions.csv")
TARGETS = Path("results/rq1_natural_20261203/targets.csv")
rng = np.random.default_rng(20261213)
B = 1000


def ann(run):
    con = sqlite3.connect(run / "run.sqlite")
    return {s: json.loads(r) for s, r in con.execute("select sample_id, result from annotations")}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def auroc(s, yy):
    s, yy = np.asarray(s, float), np.asarray(yy, int)
    r = pd.Series(s).rank().values
    n1, n0 = (yy == 1).sum(), (yy == 0).sum()
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def boot_ci(f, n):
    v = [f(rng.integers(0, n, n)) for _ in range(B)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


res = {}
# ------------------------------------------------------------------ 1 controls
for k, run in [("main", MAIN), ("sonnet", SON)]:
    r = json.load(open(run / "d7.report.json"))
    res[f"controls_{k}"] = {"passed": r["passed"], "total": r["total"]}

# ------------------------------------------------------------------ 2 agreement
A, S = ann(MAIN), ann(SON)
ids = sorted(i for i in S if i in A and not i.startswith("d7/"))
st_a = [A[i].get("status") for i in ids]
st_s = [S[i].get("status") for i in ids]
res["status"] = {"n": len(ids), "agree": float(np.mean(np.array(st_a) == np.array(st_s))), "kappa": kappa(st_a, st_s),
                 "table": pd.crosstab(pd.Series(st_a, name="main"), pd.Series(st_s, name="sonnet")).to_dict()}
rows = []
for i in ids:
    a, s = set(A[i].get("source_set") or []), set(S[i].get("source_set") or [])
    if not a or not s:
        continue
    tp = len(a & s)
    rows.append({"id": i, "n_main": len(a), "n_son": len(s), "tp": tp, "p": tp / len(a), "r": tp / len(s),
                 "f1": 2 * tp / (len(a) + len(s)), "jacc": tp / len(a | s)})
U = pd.DataFrame(rows)
U.to_csv(OUT / "unit_agreement.csv", index=False)
n = len(U)
res["units"] = {"n_both_traced": n,
                "micro_p": float(U.tp.sum() / U.n_main.sum()), "micro_r": float(U.tp.sum() / U.n_son.sum()),
                "mean_p": float(U.p.mean()), "mean_r": float(U.r.mean()), "mean_f1": float(U.f1.mean()),
                "mean_jaccard": float(U.jacc.mean()), "exact_same_set": float((U.jacc == 1).mean()),
                "mean_f1_ci": boot_ci(lambda ix: U.f1.values[ix].mean(), n),
                "mean_p_ci": boot_ci(lambda ix: U.p.values[ix].mean(), n),
                "mean_r_ci": boot_ci(lambda ix: U.r.values[ix].mean(), n)}

dm, ds_ = pd.read_csv(DIM_MAIN), pd.read_csv(DIM_SON)
J = dm.merge(ds_, on="id", suffixes=("_m", "_s"))
J = J[J.id.isin(ids)]
dims = {}
for col in ["L1a_share", "L2b_span_ratio", "I1_cov_src", "L2a_places"]:
    k = J[[f"{col}_m", f"{col}_s"]].dropna()
    if len(k) < 10:
        continue
    rho = float(k.iloc[:, 0].rank().corr(k.iloc[:, 1].rank()))
    rr = boot_ci(lambda ix: pd.Series(k.iloc[ix, 0].values).rank().corr(pd.Series(k.iloc[ix, 1].values).rank()), len(k))
    dims[col] = {"n": len(k), "spearman": rho, "ci": rr}
# strata as in RQ2: L1 tertiles of the main run on the full benchmark within each length bin; L2 one place /
# span at or below / above the median of the multi-place targets of the main run
full = dm[dm.L1a_share.notna()]
cuts = {b: np.nanpercentile(g.L1a_share, [100 / 3, 200 / 3]) for b, g in full.groupby("src_bin")}
med = float(full.loc[full.L2b_span_ratio > 0, "L2b_span_ratio"].median())


def l1cls(v, b):
    return None if pd.isna(v) else int(np.searchsorted(cuts[b], v, side="right"))


def l2cls(v):
    return None if pd.isna(v) else (0 if v == 0 else (1 if v <= med else 2))


J["l1_m"] = [l1cls(v, b) for v, b in zip(J.L1a_share_m, J.src_bin_m)]
J["l1_s"] = [l1cls(v, b) for v, b in zip(J.L1a_share_s, J.src_bin_m)]
J["l2_m"] = [l2cls(v) for v in J.L2b_span_ratio_m]
J["l2_s"] = [l2cls(v) for v in J.L2b_span_ratio_s]
for k in ["l1", "l2"]:
    x = J[[f"{k}_m", f"{k}_s"]].dropna()
    dims[f"{k}_class"] = {"n": len(x), "agree": float((x.iloc[:, 0] == x.iloc[:, 1]).mean()),
                          "kappa": kappa(x.iloc[:, 0].astype(int), x.iloc[:, 1].astype(int))}
res["dimensions"] = dims
J.to_csv(OUT / "dimension_pairs.csv", index=False)

# ------------------------------------------------------------------ 3 convergent validity (main run, all targets)
T = pd.read_csv(TARGETS, usecols=["id", "dataset", "genre", "faithful", "noncheckable"])
T = T[T.noncheckable == 0]
loc, trc = [], []
for i in T.id:
    a = A.get(i) or {}
    nf, nl = a.get("n_facts") or 0, a.get("n_located") or 0
    loc.append(nl / nf if nf else np.nan)
    trc.append(1.0 if a.get("status") == "traced" else 0.0)
T["located_share"], T["traced"] = loc, trc
rows = []
for g, m in [("all", np.ones(len(T), bool))] + [(g, (T.genre == g).values) for g in T.genre.unique()]:
    t = T[m & T.located_share.notna().values]
    rows.append({"set": g, "n": len(t), "unsup": int((t.faithful == 0).sum()),
                 "auroc_located": 100 * auroc(t.located_share, t.faithful),
                 "auroc_traced": 100 * auroc(t.traced, t.faithful),
                 "untraced_sup": 100 * (1 - t.traced[t.faithful == 1].mean()),
                 "untraced_unsup": 100 * (1 - t.traced[t.faithful == 0].mean())})
pd.DataFrame(rows).to_csv(OUT / "convergent.csv", index=False)
res["convergent_all"] = rows[0]
(OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float)[:3000])

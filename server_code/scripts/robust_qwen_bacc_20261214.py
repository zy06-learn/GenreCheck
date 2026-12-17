"""Analysis of the robustness runs (2026-12-13). CPU only, read-only.

Latency repeatability (nine local verifiers, two repeats on the stratified sample, each genre x length cell one batch):
  - per cell: ms per target in rep1, rep2 and the main run (main = all targets of the cell)
  - run-to-run: median absolute relative difference rep1 vs rep2 over cells; Spearman of cell latencies rep vs main
  - genre latency: cell latencies weighted by the main run's targets per cell (as in RQ1), for main, rep1, rep2;
    Kendall tau of the order of the verifiers by latency in every genre and overall
  - frontier: in every genre (and all genres), the BAcc of RQ1 with each latency, verifiers on the frontier
Score reproducibility: rep1 / rep2 scores against the main run's scores on the same targets.
Prompt sensitivity: Qwen3.5-9B and the Claude judge with a second prompt against the main prompt on the sample: AUROC per genre
  with bootstrap intervals over source clusters, Spearman of scores, and the order of genres by AUROC.

Usage (project root): python3 scripts/robust_analyze_20261213.py results/robust_20261213_analysis
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
R = Path("results/robust_20261213")
TAB = Path("results/rq1_natural_20261203")
NAT = TAB / "analysis_v17/nat_values.csv"
LOCAL9 = ["summac-conv-vitc", "infuse", "alignscore-large", "minicheck-bespoke7b", "factcg-official", "factcc-chunked",
          "hhem-2.1-open", "judge-qwen3.5-9b-aggrefact", "lex-rougeL-p"]
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
rng = np.random.default_rng(20261213)


def cost(path):
    rows = [json.loads(l) for l in open(path)]
    df = pd.DataFrame([{"level": r["batch_id"].split("#")[0], "n": r["attempted_count"], "s": r["batch_elapsed_s"]} for r in rows])
    return df.groupby("level").agg(n=("n", "sum"), s=("s", "sum"))


def scores(path):
    return {json.loads(l)["id"]: json.loads(l)["score"] for l in open(path)}


def one(d, pat):
    f = sorted(d.glob(pat))
    assert len(f) == 1, (d, pat, f)
    return f[0]


def kendall(a, b):
    a, b = np.asarray(a), np.asarray(b); n = len(a); s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return float(s / (n * (n - 1) / 2))


def spearman(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


main = pd.read_csv(TAB / "batches.csv")
main = main[main.config.isin(LOCAL9)]
mcell = main.groupby(["config", "level"]).agg(n=("attempted", "sum"), s=("elapsed_s", "sum")).reset_index()
mcell["ms_main"] = 1000 * mcell.s / mcell.n
counts = mcell.groupby("level").n.max()  # targets per cell in the main run
rows = []
for c in LOCAL9:
    for rep in ["rep1", "rep2"]:
        d = R / rep / c
        if not d.exists():
            continue
        k = cost(one(d, "*/cost.jsonl"))
        for lev, r in k.iterrows():
            rows.append({"config": c, "rep": rep, "level": lev, "ms": 1000 * r.s / r.n})
C = pd.DataFrame(rows).pivot_table(index=["config", "level"], columns="rep", values="ms").reset_index()
for k_ in ["rep1", "rep2"]:
    if k_ not in C:
        C[k_] = np.nan
C = C.merge(mcell[["config", "level", "ms_main"]], on=["config", "level"], how="left")
C.to_csv(OUT / "latency_cells.csv", index=False)
summ = {}
for c in LOCAL9:
    x = C[C.config == c].dropna(subset=["rep1", "ms_main"])
    if len(x) == 0:
        continue
    summ[c] = {"cells": len(x), "median_abs_rel_rep1_rep2": float(np.median(np.abs(x.rep1 - x.rep2) / x.rep1)),
               "median_abs_rel_rep1_main": float(np.median(np.abs(x.rep1 - x.ms_main) / x.ms_main)),
               "spearman_rep1_main": spearman(x.rep1, x.ms_main), "spearman_rep1_rep2": spearman(x.rep1, x.rep2) if x.rep2.notna().all() else None}


def glat(col):
    out = {}
    for c in LOCAL9:
        x = C[C.config == c].dropna(subset=[col])
        x = x.assign(w=x.level.map(counts))
        out[(c, "all")] = float((x[col] * x.w).sum() / x.w.sum())
        for g in GENRES:
            y = x[x.level.str.startswith(g + "|")]
            out[(c, g)] = float((y[col] * y.w).sum() / y.w.sum()) if len(y) else np.nan
    return out


L = {k: glat(k) for k in ["ms_main", "rep1", "rep2"]}
nat = pd.read_csv(NAT)
nat = nat[(nat.metric == "bacc") & nat.config.isin(LOCAL9)]
q = {(r.config, r.genre): r.genre_value for r in nat.itertuples()}
q.update({(r.config, "all"): r.overall_value for r in nat.itertuples()})


def frontier(lat, g):
    vs = [c for c in LOCAL9 if np.isfinite(lat[(c, g)])]
    return sorted(c for c in vs if not any(q[(o, g)] > q[(c, g)] and lat[(o, g)] < lat[(c, g)] for o in vs if o != c))


gl = []
for g in ["all"] + GENRES:
    vs = [c for c in LOCAL9 if all(np.isfinite(L[k][(c, g)]) for k in ["ms_main", "rep1"])]
    fm, f1, f2 = frontier(L["ms_main"], g), frontier(L["rep1"], g), frontier(L["rep2"], g)
    gl.append({"set": g, "tau_rep1_main": kendall([L["rep1"][(c, g)] for c in vs], [L["ms_main"][(c, g)] for c in vs]),
               "tau_rep1_rep2": kendall([L["rep1"][(c, g)] for c in vs], [L["rep2"][(c, g)] for c in vs]) if all(np.isfinite(L["rep2"][(c, g)]) for c in vs) else None,
               "frontier_main": fm, "frontier_rep1": f1, "frontier_rep2": f2,
               "same_frontier_rep1": fm == f1, "same_frontier_rep2": fm == f2,
               **{f"ms_{k}_{c}": L[k][(c, g)] for k in L for c in LOCAL9}})
pd.DataFrame(gl).to_csv(OUT / "latency_genres.csv", index=False)

# ---------------------------------------------------------------- score reproducibility
T = pd.read_csv(TAB / "targets.csv")
T = T.set_index("id")
rep = {}
for c in LOCAL9:
    for r_ in ["rep1", "rep2"]:
        d = R / r_ / c
        if not d.exists():
            continue
        s = scores(one(d, "*/scores.jsonl"))
        ids = [i for i in s if i in T.index and s[i] is not None and np.isfinite(T.at[i, c])]
        a = np.array([s[i] for i in ids], float); b = T.loc[ids, c].values.astype(float)
        rep[f"{c}:{r_}"] = {"n": len(ids), "max_abs_diff": float(np.max(np.abs(a - b))) if ids else None,
                            "share_equal_1e-4": float(np.mean(np.abs(a - b) <= 1e-4)) if ids else None,
                            "spearman": spearman(a, b) if ids else None}

# ---------------------------------------------------------------- prompt sensitivity
# Second prompt against the main prompt on the sample: Qwen3.5-9B (direct log-odds vs AggreFact) and the Claude judge
# (DirectJudge wording with a probability vs AggreFact wording with a probability).
def au(sc, yy):
    r = pd.Series(sc).rank().values; yy = np.asarray(yy, int); n1, n0 = yy.sum(), (1 - yy).sum()
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) * 100 if n1 and n0 else np.nan


pr = {}
for name, pdir, main in [("qwen", R / "prompt" / "llm-qwen3.5-9b-direct", "judge-qwen3.5-9b-aggrefact")]:
    # the Claude judges on the sample are analysed by claude_sample_20261213.py
    if not pdir.exists():
        continue
    s = scores(one(pdir, "*/scores.jsonl"))
    ids = [i for i in s if i in T.index and s[i] is not None and T.at[i, "noncheckable"] == 0 and np.isfinite(T.at[i, main])]
    D = T.loc[ids, ["genre", "faithful", "source_cluster_id", main]].copy()
    D["direct"] = [s[i] for i in ids]
    rows = []
    for g in ["all"] + GENRES:
        x = D if g == "all" else D[D.genre == g]
        bs = []
        if g != "all":
            cl = x.source_cluster_id.unique()
            for _ in range(0):
                pick = rng.choice(cl, len(cl)); xb = pd.concat([x[x.source_cluster_id == k] for k in pick])
                bs.append(au(xb.direct, xb.faithful) - au(xb[main], xb.faithful))
        rows.append({"set": g, "n": len(x), "unsup": int((x.faithful == 0).sum()),
                     "auroc_main": au(x[main], x.faithful), "auroc_direct": au(x.direct, x.faithful),
                     "diff_lo": float(np.nanpercentile(bs, 2.5)) if bs else None, "diff_hi": float(np.nanpercentile(bs, 97.5)) if bs else None,
                     "spearman_scores": spearman(x.direct, x[main])})
    P = pd.DataFrame(rows); P.to_csv(OUT / f"prompt_genres_{name}.csv", index=False)
    g8 = P[P.set != "all"]
    pr[name] = {"n": len(D), "failed": int(sum(v is None for v in s.values())),
                "genre_order_spearman": spearman(g8.auroc_main, g8.auroc_direct), "all": rows[0]}
(OUT / "summary.json").write_text(json.dumps({"latency": summ, "scores": rep, "prompt": pr}, indent=1, default=float))
print(json.dumps({"latency": summ, "prompt": pr}, indent=1, default=float)[:4000])
print(pd.DataFrame(gl)[["set", "tau_rep1_main", "tau_rep1_rep2", "same_frontier_rep1", "same_frontier_rep2"]].to_string())

# BAcc of the two Qwen prompts on the sample, one threshold per prompt tuned on the whole sample (as for the Claude table)
def best_thr(sc, yy):
    sc = np.asarray(sc, float); yy = np.asarray(yy, int); best = (-1, None)
    for t in np.unique(sc):
        p = sc >= t; tpr = (p & (yy == 1)).sum() / (yy == 1).sum(); tnr = (~p & (yy == 0)).sum() / (yy == 0).sum()
        if (tpr + tnr) / 2 > best[0]: best = ((tpr + tnr) / 2, t)
    return best[1]
def bacc(sc, yy, t):
    sc = np.asarray(sc, float); yy = np.asarray(yy, int); p = sc >= t
    return 50 * ((p & (yy == 1)).sum() / (yy == 1).sum() + (~p & (yy == 0)).sum() / (yy == 0).sum())
tm, td = best_thr(D[main], D.faithful), best_thr(D.direct, D.faithful)
out = [{"set": g, "bacc_main": bacc((D if g == "all" else D[D.genre == g])[main], (D if g == "all" else D[D.genre == g]).faithful, tm),
        "bacc_direct": bacc((D if g == "all" else D[D.genre == g]).direct, (D if g == "all" else D[D.genre == g]).faithful, td)} for g in ["all"] + GENRES]
pd.DataFrame(out).to_csv(OUT / "prompt_bacc_qwen.csv", index=False); print(pd.DataFrame(out).round(1).to_string())

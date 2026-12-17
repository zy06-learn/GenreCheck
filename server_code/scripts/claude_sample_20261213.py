"""Claude judges on the stratified sample (2026-12-13): main judge (Sonnet 5.5, AggreFact prompt + probability, scores
from the main run), the same model with a second prompt (DirectJudge wording + probability), and Opus 5.5 with the
main prompt (frontier reference). Same targets for all three (analysis set, every score present).

Per genre: AUROC; BAcc with one threshold per judge tuned on the whole sample; paired AUROC difference against the
main judge with a cluster bootstrap over source clusters; Spearman of the genre order; spend per target.
The sample is stratified by genre and length bin, so values describe the sample, not the natural distribution.

Usage (project root): python3 scripts/claude_sample_20261213.py OUT_DIR
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
T = pd.read_csv("results/rq1_natural_20261203/targets.csv").set_index("id")
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
RUNS = {"direct": "results/robust_20261213_claude_direct/judge-claude-sonnet-5.5-direct-conf/robust_sample_20261213/scores.jsonl",
        "opus": "results/robust_20261213_claude_opus/judge-claude-opus-5.5-conf/robust_sample_20261213/scores.jsonl"}
MAIN = "judge-claude-sonnet-5.5-conf"
rng = np.random.default_rng(20261213)
S, usd, failed = {}, {}, {}
for k, p in RUNS.items():
    rows = [json.loads(l) for l in open(p)]
    S[k] = {r["id"]: r["score"] for r in rows}
    usd[k] = sum((r.get("aux") or {}).get("usd", 0) or 0 for r in rows) / len(rows)
    failed[k] = sum(r["score"] is None for r in rows)
ids = [i for i in S["direct"] if i in T.index and T.at[i, "noncheckable"] == 0 and np.isfinite(T.at[i, MAIN])
       and S["direct"][i] is not None and S["opus"].get(i) is not None]
D = T.loc[ids, ["genre", "faithful", "source_cluster_id", MAIN]].rename(columns={MAIN: "main"}).copy()
for k in RUNS:
    D[k] = [S[k][i] for i in ids]
J = ["main", "direct", "opus"]


def au(s, y):
    r = pd.Series(np.asarray(s, float)).rank().values; y = np.asarray(y, int); n1, n0 = y.sum(), (1 - y).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) * 100 if n1 and n0 else np.nan


def bacc(s, y, t):
    s, y = np.asarray(s, float), np.asarray(y, int); p = s >= t
    return 50 * (p[y == 1].mean() + (~p[y == 0]).mean())


thr = {}
for j in J:
    cands = np.unique(D[j])
    thr[j] = float(max(cands, key=lambda t: bacc(D[j], D.faithful, t)))
rows = []
for g in ["all"] + GENRES:
    x = D if g == "all" else D[D.genre == g]
    o = {"set": g, "n": len(x), "unsup": int((x.faithful == 0).sum())}
    for j in J:
        o[f"auroc_{j}"] = au(x[j], x.faithful); o[f"bacc_{j}"] = bacc(x[j], x.faithful, thr[j])
    cl = x.source_cluster_id.unique(); grp = {k: v for k, v in x.groupby("source_cluster_id")}
    bs = {j: [] for j in ("direct", "opus")}
    for _ in range(1000):
        xb = pd.concat([grp[k] for k in rng.choice(cl, len(cl))])
        for j in bs:
            bs[j].append(au(xb[j], xb.faithful) - au(xb.main, xb.faithful))
    for j in bs:
        o[f"d_{j}_lo"], o[f"d_{j}_hi"] = float(np.nanpercentile(bs[j], 2.5)), float(np.nanpercentile(bs[j], 97.5))
    rows.append(o)
P = pd.DataFrame(rows); P.to_csv(OUT / "by_genre.csv", index=False)
g8 = P[P.set != "all"]
summ = {"n": len(D), "failed": failed, "usd_per_target": usd, "thresholds": thr,
        "genre_order_spearman_auroc": {j: float(g8.auroc_main.rank().corr(g8[f"auroc_{j}"].rank())) for j in ("direct", "opus")},
        "genre_order_spearman_bacc": {j: float(g8.bacc_main.rank().corr(g8[f"bacc_{j}"].rank())) for j in ("direct", "opus")}}
(OUT / "summary.json").write_text(json.dumps(summ, indent=1))
pd.set_option("display.width", 250)
print(json.dumps(summ, indent=1)); print(P.round(1).to_string())

"""v13 (2026-12-11): v12 plus gaps at equal length against the mixed benchmark in the same length bins (AUROC, BAcc, FNR, FPR, time per 1K tokens). See the v13 section at the end.
v12 (2026-12-11): v11 plus the RQ1 result tables: genre table at equal length with time per 1K tokens, tasks at <=512 tokens with latency, ranking table with latency, and compute return (slopes per doubling of latency, frontiers, budget selection loss, method ladders). Qwen3.5-0.8B excluded from v12 pools (runaway generation, 11.7% unparsed). See the v12 section at the end.
v11 (2026-12-11): AUROC and BAcc are both main quality metrics (user, 2026-12-11); FNR/FPR stay as the error-direction
analysis. Rankings are also computed by AUROC (verifiers with continuous scores). A verifier-genre pair fails to transfer
when, at equal length, BAcc or AUROC or E is significantly lower, or it falls significantly below a verifier it beats
on the natural distribution (by BAcc, AUROC or E). Uniform failure is also computed at equal length (every verifier
significantly lower in BAcc or AUROC). New output efficiency_split.csv: log E ratio = quality part + time part, exactly,
without length control (genre against all other genres) and at equal length (per cell against the other genres in the
bin, averaged over the genre's comparable cells). Everything else is unchanged from v10.
v10 (2026-12-03): the pool is complete (Qwen3.5 0.8B-9B judges and Bespoke-MiniCheck-7B finished; both 27B judges dropped by the user on 2026-12-01). The configuration of each method is now chosen in code, not by hand: the configuration with the highest BAcc on the natural distribution (same out-of-fold threshold rule), written to selection.csv. Everything else is unchanged from v9.
v9 (2026-11-25): Claude Sonnet 5.5 in the main set is the confidence run (0-100 probability, continuous score, same
threshold rule as other continuous verifiers); the yes/no run is kept under its own name. RQ1 on the natural distribution (Benchmark Construction, Section 2): does verifier efficiency transfer across genres?

Metrics (positive class = supported): AUROC, BAcc = (TPR+TNR)/2, FNR = 1-TPR, FPR = 1-TNR, latency L (batch wall time /
attempted targets, ms) and efficiency score E = z(BAcc) - z(log10 L), z over the local verifiers on the whole analysis
set (same constants everywhere). Continuous scores use one pooled threshold maximizing BAcc, fitted by five-fold
cross-validation over sources (out-of-fold decisions); binary verifiers use score >= 0.5.

Analyses
  overall        every metric on the natural distribution
  genre gaps     Delta m = m(genre) - m(all other genres); significant when the 95% interval excludes 0;
                 uniform failure = BAcc significantly lower for every verifier; at chance = BAcc interval includes 0.5
  equal length   genre x length cells with >= 100 targets and >= 20 of each class; cell gap against the equal-weight
                 mean of the other genres' eligible cells in the same bin; genre value = mean over its comparable cells
  rankings       by BAcc and by E: natural, per genre, per genre at equal length; Kendall tau-b against the natural
                 ranking on point values; a reversal (natural a > b) is significant when a > b holds in <= 2.5% of
                 resamples of the setting
  transfer       verifier-genre pair transfers when, at equal length, neither BAcc nor E is significantly lower and the
                 verifier does not fall significantly below a verifier it beats on the natural distribution
Intervals: 1,000 bootstrap resamples of sources, shared by all statistics (paired). Latency carries no interval.

Usage: python3 scripts/analyze_rq1_v8_20261125.py TABLE_DIR OUT_DIR      (OUT_DIR must not exist)
(v8, 2026-11-25: task split reduced to two tasks, summarization (generic and topic-focused) and grounded QA.
v7 added the task split: metrics per task (grounded QA, generic summary, topic-focused
summary), the task contrast inside meetings and interviews, and genre gaps among summarization genres only (other
genres without grounded QA as the reference). Latency of these groups is the target-weighted mean of the timed
genre x length cells. Outputs task.csv, task_within.csv, genre_gaps_summ.csv. v6: E is multiplicative, E = Q / T with Q = 2^z(ln BAcc) and T = 2^z(ln L), z over the selected
local verifiers: quality and time on one scale, where 2 means one pool standard deviation above average.
E = 1 is the pool average and E gaps are ratios. Internally the analysis works on log2 E and converts at output. v5 of v4: RQ1 uses one configuration per method, the best on the natural distribution; E is standardized over
the local verifiers among them. The other configurations are kept for later analyses.)
Outputs: numbers.json, overall.csv, genre_gaps.csv, genre_summary.csv, length_cells.csv, length_gaps.csv,
         rankings.csv, reversals.csv, transfer.csv
"""
import json, sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

TAB, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=False)
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
BINS = ["<=512", "512-1K", "1-2K", "2-4K", "4-8K", ">8K"]
NAMES = [("summac-zs-vitc-fullread", "SummaC-ZS"), ("summac-conv-vitc", "SummaC-Conv"), ("infuse", "InFusE"),
         ("alignscore-base", "AlignScore-base"), ("alignscore-large", "AlignScore-large"),
         ("minicheck-rbta", "MiniCheck-RoBERTa"), ("minicheck-dbta", "MiniCheck-DeBERTa"),
         ("minicheck-ft5", "MiniCheck-FT5"), ("minicheck-bespoke7b", "Bespoke-MiniCheck-7B"),
         ("factcg-official", "FactCG"), ("factcc-official", "FactCC"), ("factcc-chunked", "FactCC, chunked"),
         ("hhem-2.1-open", "HHEM-2.1-Open"), ("hhem-1.0-open", "HHEM-1.0-Open"),
         ("judge-qwen3.5-0.8b-aggrefact", "Qwen3.5-0.8B"), ("judge-qwen3.5-2b-aggrefact", "Qwen3.5-2B"),
         ("judge-qwen3.5-4b-aggrefact", "Qwen3.5-4B"), ("judge-qwen3.5-9b-aggrefact", "Qwen3.5-9B"),
         ("judge-qwen3.5-27b-aggrefact", "Qwen3.5-27B"), ("judge-qwen3.8-27b-aggrefact", "Qwen3.8-27B"),
         ("judge-claude-sonnet-5.5-whole", "Claude Sonnet 5.5 (yes/no)"), ("judge-claude-sonnet-5.5-conf", "Claude Sonnet 5.5"), ("lex-rougeL-p", "ROUGE-L")]
API = {"judge-claude-sonnet-5.5-whole", "judge-claude-sonnet-5.5-conf"}
FAMILY = {"SummaC": ["summac-zs-vitc-fullread", "summac-conv-vitc"], "InFusE": ["infuse"],
          "AlignScore": ["alignscore-base", "alignscore-large"],
          "MiniCheck": ["minicheck-rbta", "minicheck-dbta", "minicheck-ft5", "minicheck-bespoke7b"],
          "FactCG": ["factcg-official"], "FactCC": ["factcc-official", "factcc-chunked"],
          "HHEM": ["hhem-2.1-open", "hhem-1.0-open"],
          "Qwen judge": ["judge-qwen3.5-0.8b-aggrefact", "judge-qwen3.5-2b-aggrefact", "judge-qwen3.5-4b-aggrefact",
                         "judge-qwen3.5-9b-aggrefact"],
          "ROUGE-L": ["lex-rougeL-p"], "Claude": ["judge-claude-sonnet-5.5-conf"]}
B, K, SEED = 1000, 5, 20261124
MIN_CELL, MIN_CLASS = 100, 20
rng = np.random.default_rng(SEED)

info = json.loads((TAB / "verifiers.json").read_text())
d = pd.read_csv(TAB / "targets.csv")
d = d[d.noncheckable == 0].reset_index(drop=True)
y = d.faithful.values.astype(int)
cl = d.source_cluster_id.astype("category").cat.codes.values
ncl = cl.max() + 1
fold = rng.permutation(np.arange(ncl) % K)[cl]
draw = np.stack([np.bincount(rng.integers(0, ncl, ncl), minlength=ncl) for _ in range(B)])
W = draw[:, cl].astype(np.float32)  # B x n, paired across all statistics
ALL = np.ones(len(d), bool)
GM = {g: (d.genre == g).values for g in GENRES}
REST = {g: ~GM[g] for g in GENRES}
CELL = {(g, b): GM[g] & (d.src_bin == b).values for g in GENRES for b in BINS}
ELIG = [k for k, m in CELL.items() if m.sum() >= MIN_CELL and (y[m] == 1).sum() >= MIN_CLASS and (y[m] == 0).sum() >= MIN_CLASS]
# a cell is comparable when another genre has an eligible cell in the same bin
COMP = [k for k in ELIG if any(k2[1] == k[1] and k2[0] != k[0] for k2 in ELIG)]
ci = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
sig = lambda a: bool(np.nanpercentile(a, 2.5) > 0 or np.nanpercentile(a, 97.5) < 0)


def best_threshold(s, yy):
    o = np.argsort(-s, kind="mergesort")
    s_, y_ = s[o], yy[o]
    tp, fp = np.cumsum(y_), np.cumsum(1 - y_)
    P, N = y_.sum(), len(y_) - y_.sum()
    last = np.append(s_[1:] != s_[:-1], True)
    ba = 0.5 * (tp / max(P, 1) + (N - fp) / max(N, 1))
    ba[~last] = -1
    return float(s_[int(np.argmax(ba))])


def oof_decisions(s, ok):
    pred = np.full(len(s), np.nan)
    for k in range(K):
        fit, app = ok & (fold != k), ok & (fold == k)
        if app.any():
            pred[app] = s[app] >= best_threshold(s[fit], y[fit])
    return pred



def nat_bacc(c):
    """point BAcc on the natural distribution (scored targets), same decision rule as the main analysis"""
    s = d[c].values.astype(float)
    ok = ~np.isnan(s)
    pred = np.where(ok, (s >= 0.5).astype(float), np.nan) if info[c]["binary"] else oof_decisions(s, ok)
    p, yy = pred[ok] == 1, y[ok]
    return float(0.5 * (p[yy == 1].mean() + (~p[yy == 0]).mean()))


CAND = [(f, c, nat_bacc(c)) for f, cs in FAMILY.items() for c in cs if c in info]
SEL = {}
for f, c, b in CAND:
    if f not in SEL or b > SEL[f][1]:
        SEL[f] = (c, b)
pd.DataFrame([{"method": f, "config": c, "bacc": b, "selected": SEL[f][0] == c} for f, c, b in CAND]).to_csv(
    OUT / "selection.csv", index=False)
VER = [(c, n) for c, n in NAMES if c in {v[0] for v in SEL.values()}]
print("selected:", [n for _, n in VER], flush=True)

def rates(pred, mask):
    """point (TPR, TNR) and bootstrap arrays on scored targets in mask"""
    m = mask & ~np.isnan(pred)
    p, yy = pred[m] == 1, y[m]
    tpr, tnr = float(p[yy == 1].mean()), float((~p[yy == 0]).mean())
    ww = W[:, m]
    tpr_b = ww[:, (yy == 1) & p].sum(1) / ww[:, yy == 1].sum(1)
    tnr_b = ww[:, (yy == 0) & ~p].sum(1) / ww[:, yy == 0].sum(1)
    return tpr, tnr, tpr_b, tnr_b


def auroc(s, mask):
    """point AUROC and bootstrap array (weighted Mann-Whitney, ties count one half)"""
    m = mask & ~np.isnan(s)
    sv, yy = s[m], y[m]
    o = np.argsort(sv, kind="mergesort")
    sv, yy = sv[o], yy[o]
    starts = np.flatnonzero(np.r_[True, sv[1:] != sv[:-1]])
    ww = W[:, m][:, o]
    one = np.ones((1, len(sv)), np.float32)
    out = []
    for w in (one, ww):
        wn = np.add.reduceat(w * (yy == 0), starts, axis=1)
        wp = np.add.reduceat(w * (yy == 1), starts, axis=1)
        below = np.cumsum(wn, 1) - wn
        a = (wp * (below + 0.5 * wn)).sum(1) / (wp.sum(1) * wn.sum(1))
        out.append(a)
    return float(out[0][0]), out[1]


# latency per target (ms) for any set of genre|bin levels
cost = pd.read_csv(TAB / "batches.csv")
cost["genre"] = cost.level.str.split("|").str[0]
cost["bin"] = cost.level.str.split("|").str[1]


def latency(c, genres=None, bins=None):
    cc = cost[cost.config == c]
    if genres is not None:
        cc = cc[cc.genre.isin(genres)]
    if bins is not None:
        cc = cc[cc.bin.isin(bins)]
    return float(1000 * cc.elapsed_s.sum() / cc.attempted.sum()) if cc.attempted.sum() else None



# ================================================================== RQ2 controlled edits E1/E2 (2026-12-13)
# Appended to lines 1-183 of the final RQ1 analysis, which gives the RQ1 targets, folds and selected verifiers.
# Usage (project root):
#   python -u scripts/analyze_rq2_controlled_20261213.py results/rq1_natural_20261203 results/rq2_controlled_20261213
# Sets: E1 = rq2_e1_v3l_20261206, E2 = rq2_e2_v5l_20261206 (the two final sets share the same 2,447 base items).
# Scores: each configuration's controlled run, plus the earlier run named in reuse.jsonl for items whose verifier
# input is identical to an item scored before. Latency per item: amortized seconds per attempt of the batch that
# scored it. Decisions: each base item's RQ1 fold threshold (fit on the natural targets of the other folds), so the
# unedited condition reproduces the RQ1 decisions. Contrasts are paired on items scored in both conditions;
# intervals: bootstrap over the source clusters of the base items (B = 1000).
# Outputs: items.csv, values.csv, contrasts.csv, failures.csv
import ast
ROOT = TAB.parent.parent
LOC9 = [c for c, _ in VER if c not in API]
NAME = dict(VER)
SETS = {"E1": "rq2_e1_v3l_20261206", "E2": "rq2_e2_v5l_20261206"}
ID2I = {v: i for i, v in enumerate(d.id.values)}

# thresholds per fold (RQ1 OOF rule)
THR = {}
for c in LOC9:
    sv = d[c].values.astype(float)
    ok = ~np.isnan(sv)
    THR[c] = [best_threshold(sv[ok & (fold != k)], y[ok & (fold != k)]) for k in range(K)]


def load_run(run):
    sc, lat = {}, {}
    for line in open(ROOT / run / "scores.jsonl"):
        r = json.loads(line)
        sc[r["id"]] = r["score"]
    for line in open(ROOT / run / "cost.jsonl"):
        r = json.loads(line)
        for sid in r["sample_ids"]:
            lat[sid] = 1000 * r["amortized_s_per_attempt"]
    return sc, lat


RUNS = {}


def run(runpath):
    if runpath not in RUNS:
        RUNS[runpath] = load_run(runpath)
    return RUNS[runpath]


items = []
for E, stem in SETS.items():
    for line in open(ROOT / f"data/benchmark_v2/{stem}.jsonl"):
        r = json.loads(line)
        meta = r[E.lower()] if isinstance(r[E.lower()], dict) else ast.literal_eval(r[E.lower()])
        cond = (f"{meta['level']}-{meta['position']}" if E == "E1" else meta["condition"])
        items.append({"E": E, "id": r["id"], "base_id": meta["base_id"], "cond": cond, "genre": r["genre"],
                      "faithful": int(r["faithful"]), "src_tokens": r["ref_tokens"]["sources"],
                      "n_places": meta.get("n_places"), "move_unit": meta.get("move_unit")})
it = pd.DataFrame(items)
it["bi"] = it.base_id.map(ID2I)
print("items", len(it), "base not in analysis set:", int(it.bi.isna().sum()), flush=True)
it = it[it.bi.notna()].reset_index(drop=True)
it["bi"] = it.bi.astype(int)
assert (it.faithful.values == y[it.bi.values]).all()
for c in LOC9:
    for E, stem in SETS.items():
        own_sc, own_lat = run(f"results/rq2_controlled_runs_20261206/{c}/{stem}")
        reuse = {}
        for line in open(ROOT / f"results/rq2_verifier_need_20261206/{stem}/{c}/reuse.jsonl"):
            r = json.loads(line)
            reuse[r["id"]] = (r["from_run"], r["from_id"])
        m = (it.E == E).values
        scv, latv = [], []
        for iid in it.id.values[m]:
            if iid in reuse:
                rs, rl = run(reuse[iid][0]); key = reuse[iid][1]
            else:
                rs, rl, key = own_sc, own_lat, iid
            v = rs.get(key)
            scv.append(np.nan if v is None else float(v)); latv.append(rl.get(key, np.nan))
        it.loc[m, f"s:{c}"] = scv
        it.loc[m, f"lat:{c}"] = latv
    print("loaded", c, flush=True)
fold_i = fold[it.bi.values]
for c in LOC9:
    sv = it[f"s:{c}"].values
    thr = np.array(THR[c])[fold_i]
    it[f"p:{c}"] = np.where(np.isnan(sv), np.nan, (sv >= thr).astype(float))
it.drop(columns=[]).to_csv(OUT / "items.csv", index=False)

# failures per condition
fr = []
for (E, cond), g in it.groupby(["E", "cond"]):
    for c in LOC9:
        fr.append({"E": E, "cond": cond, "config": c, "verifier": NAME[c], "items": len(g),
                   "failed": int(g[f"s:{c}"].isna().sum())})
pd.DataFrame(fr).to_csv(OUT / "failures.csv", index=False)

# bootstrap over source clusters of the base items
rng2 = np.random.default_rng(SEED)
bcl = d.source_cluster_id.astype("category").cat.codes.values


def wauc(s, yy, w):
    o = np.argsort(s, kind="mergesort")
    s, yy, w = s[o], yy[o], w[:, o]
    st = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    wn = np.add.reduceat(w * (yy == 0), st, axis=1)
    wp = np.add.reduceat(w * (yy == 1), st, axis=1)
    below = np.cumsum(wn, 1) - wn
    return (wp * (below + 0.5 * wn)).sum(1) / (wp.sum(1) * wn.sum(1))


def qual(sv, pv, lv, yy, w):
    """rows of w: weights (first row = point). returns dict metric -> array"""
    tpr = (w * ((pv == 1) & (yy == 1))).sum(1) / (w * (yy == 1)).sum(1)
    tnr = (w * ((pv == 0) & (yy == 0))).sum(1) / (w * (yy == 0)).sum(1)
    return {"auroc": 100 * wauc(sv, yy, w), "bacc": 50 * (tpr + tnr), "fnr": 100 * (1 - tpr),
            "fpr": 100 * (1 - tnr), "lat": (w * lv).sum(1) / w.sum(1)}


CONTRASTS = {"E1": [(f"{L}-start", "orig-start") for L in [1024, 2048, 4096, 8192]] +
                   [("4096-middle", "4096-start"), ("4096-end", "4096-start")],
             "E2": [("d_orig", "orig"), ("d_gathered", "d_orig"), ("d_spread", "d_orig"), ("d_control", "d_orig"),
                    ("d_spread", "d_control"), ("d_spread", "d_gathered")]}
vrows, crows = [], []
for E in SETS:
    e = it[it.E == E]
    piv = {cond: g.set_index("base_id") for cond, g in e.groupby("cond")}
    for genre in ["all"] + GENRES:
        for c in LOC9:
            for cond, g in piv.items():
                g = g if genre == "all" else g[g.genre == genre]
                ok = g[f"s:{c}"].notna().values
                if ok.sum() < 20 or len(set(g.faithful.values[ok])) < 2:
                    continue
                q = qual(g[f"s:{c}"].values[ok], g[f"p:{c}"].values[ok], g[f"lat:{c}"].values[ok],
                         g.faithful.values[ok], np.ones((1, ok.sum())))
                vrows.append({"E": E, "cond": cond, "genre": genre, "config": c, "verifier": NAME[c],
                              "n": int(ok.sum()), "src_tokens": float(g.src_tokens.values[ok].mean()),
                              **{k: float(v[0]) for k, v in q.items()}})
            for a, b in CONTRASTS[E]:
                if a not in piv or b not in piv:
                    continue
                ga, gb = piv[a], piv[b]
                if genre != "all":
                    ga, gb = ga[ga.genre == genre], gb[gb.genre == genre]
                common = ga.index.intersection(gb.index)
                ga, gb = ga.loc[common], gb.loc[common]
                ok = (ga[f"s:{c}"].notna() & gb[f"s:{c}"].notna()).values
                ga, gb = ga[ok], gb[ok]
                yy = ga.faithful.values
                if len(ga) < 20 or (yy == 1).sum() < 5 or (yy == 0).sum() < 5:
                    continue
                cl_ = bcl[ga.bi.values]
                u, inv = np.unique(cl_, return_inverse=True)
                draws = np.stack([np.bincount(rng2.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(B)])
                w = np.concatenate([np.ones((1, len(u))), draws])[:, inv].astype(np.float32)
                qa = qual(ga[f"s:{c}"].values, ga[f"p:{c}"].values, ga[f"lat:{c}"].values, yy, w)
                qb = qual(gb[f"s:{c}"].values, gb[f"p:{c}"].values, gb[f"lat:{c}"].values, yy, w)
                row = {"E": E, "a": a, "b": b, "genre": genre, "config": c, "verifier": NAME[c], "n": len(ga),
                       "n_unsupported": int((yy == 0).sum()),
                       "tok_a": float(ga.src_tokens.mean()), "tok_b": float(gb.src_tokens.mean())}
                for k in qa:
                    dd = qa[k] - qb[k]
                    row.update({f"{k}_a": float(qa[k][0]), f"{k}_b": float(qb[k][0]), f"{k}_d": float(dd[0]),
                                f"{k}_lo": ci(dd[1:])[0], f"{k}_hi": ci(dd[1:])[1], f"{k}_sig": sig(dd[1:])})
                crows.append(row)
        print(E, genre, flush=True)
pd.DataFrame(vrows).to_csv(OUT / "values.csv", index=False)
pd.DataFrame(crows).to_csv(OUT / "contrasts.csv", index=False)
print("done ->", OUT, flush=True)

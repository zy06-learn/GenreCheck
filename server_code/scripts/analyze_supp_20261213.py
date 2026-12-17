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


# ================================================================== supplementary analyses (2026-12-13)
# Appended to lines 1-183 of the final RQ1 analysis. Usage (project root):
#   python -u scripts/analyze_supp_20261213.py results/rq1_natural_20261203 results/supp_20261213
# No verifier is run again; RQ1 out-of-fold decisions (one pooled threshold) and RQ1 latencies.
#  1 dataset_cells.csv      every verifier on every genre x dataset cell (AUROC, BAcc with CI, FNR, FPR, latency)
#                           latency of a cell = mean over its targets of the verifier's per-target latency in the
#                           target's genre x length cell (latency is measured per genre x length batch)
#  2 within_dataset.csv     genres inside the two datasets that span many genres under one protocol
#                           (unisumeval, msumbench): genre value vs the dataset's value, paired bootstrap
#    within_dataset_corr.json  agreement of these genre differences with the full-benchmark ones (Pearson r, CI)
#  3 shared_failures.csv    targets judged wrongly by all nine local verifiers, by set and label
#  4 examples.jsonl         candidate case-study targets (all nine wrong), with text
ROOT = TAB.parent.parent
VER10 = [c for c, _ in VER]
LOC9 = [c for c in VER10 if c not in API]
CLAUDE = [c for c in VER10 if c in API][0]
NAMEALL = dict(NAMES)
BIN, GEN, DS = d.src_bin.values, d.genre.values, d.dataset.values
SC = {c: d[c].values.astype(float) for c in VER10}
OK = {c: ~np.isnan(SC[c]) for c in VER10}
LATC = {c: {(g, b): latency(c, [g], [b]) for g in GENRES for b in BINS} for c in LOC9}
LAT = {c: np.array([LATC[c][(g, b)] if LATC[c][(g, b)] is not None else np.nan for g, b in zip(GEN, BIN)]) for c in LOC9}
PRED = {c: oof_decisions(SC[c], OK[c]) for c in VER10}
print("decisions done", flush=True)


def metrics(c, m):
    tpr, tnr, tpr_b, tnr_b = rates(PRED[c], m)
    a, a_b = auroc(SC[c], m)
    return {"auroc": 100 * a, "bacc": 50 * (tpr + tnr), "fnr": 100 * (1 - tpr), "fpr": 100 * (1 - tnr)}, \
        100 * a_b, 50 * (tpr_b + tnr_b)


# ---------------------------------------------------------------- 1 genre x dataset cells
rows = []
for g in GENRES:
    for ds in sorted(set(DS[GM[g]])):
        m = GM[g] & (DS == ds)
        for c in VER10:
            v, _, bb = metrics(c, m)
            rows.append({"genre": g, "dataset": ds, "verifier": NAMEALL[c], "n": int(m.sum()),
                         "unsup_share": float(100 * (y[m] == 0).mean()), **v,
                         "bacc_lo": ci(bb)[0], "bacc_hi": ci(bb)[1],
                         "latency_ms": float(np.nanmean(LAT[c][m])) if c in LOC9 else None})
pd.DataFrame(rows).to_csv(OUT / "dataset_cells.csv", index=False)
print("cells done", flush=True)

# ---------------------------------------------------------------- 2 genres within one dataset
full = {}
for c in VER10:
    va, ab, bb = metrics(c, ALL)
    for g in GENRES:
        vg, agb, bgb = metrics(c, GM[g])
        full[(c, g)] = (vg["auroc"] - va["auroc"], vg["bacc"] - va["bacc"], agb - ab, bgb - bb)
rows, corr_rows = [], []
for ds in ["unisumeval", "msumbench"]:
    D = DS == ds
    gl = [g for g in GENRES if (D & GM[g]).sum() >= MIN_CELL and (y[D & GM[g]] == 0).sum() >= MIN_CLASS
          and (y[D & GM[g]] == 1).sum() >= MIN_CLASS]
    xa, xb, fa, fb, xab, xbb, fab, fbb = [], [], [], [], [], [], [], []
    for c in VER10:
        vd, adb, bdb = metrics(c, D)
        for g in gl:
            vg, agb, bgb = metrics(c, D & GM[g])
            da, db = agb - adb, bgb - bdb
            rows.append({"dataset": ds, "genre": g, "verifier": NAMEALL[c], "n": int((D & GM[g]).sum()),
                         "unsup_share": float(100 * (y[D & GM[g]] == 0).mean()), **vg,
                         "ds_auroc": vd["auroc"], "ds_bacc": vd["bacc"], "ds_fnr": vd["fnr"], "ds_fpr": vd["fpr"],
                         "auroc_sig": sig(da), "bacc_sig": sig(db),
                         "auroc_dir": int(np.sign(vg["auroc"] - vd["auroc"])) if sig(da) else 0,
                         "bacc_dir": int(np.sign(vg["bacc"] - vd["bacc"])) if sig(db) else 0,
                         "full_auroc_d": full[(c, g)][0], "full_bacc_d": full[(c, g)][1],
                         "latency_ms": float(np.nanmean(LAT[c][D & GM[g]])) if c in LOC9 else None})
            xa.append(vg["auroc"] - vd["auroc"]); xb.append(vg["bacc"] - vd["bacc"])
            fa.append(full[(c, g)][0]); fb.append(full[(c, g)][1])
            xab.append(da); xbb.append(db); fab.append(full[(c, g)][2]); fbb.append(full[(c, g)][3])

    def rr(x, f, xbt, fbt):
        r = float(np.corrcoef(x, f)[0, 1])
        X, F = np.stack(xbt, 1), np.stack(fbt, 1)
        rb = np.array([np.corrcoef(X[i], F[i])[0, 1] for i in range(B)])
        return r, ci(rb)
    ra, ra_ci = rr(xa, fa, xab, fab)
    rb_, rb_ci = rr(xb, fb, xbb, fbb)
    corr_rows.append({"dataset": ds, "genres": gl, "pairs": len(xa), "r_auroc": ra, "r_auroc_ci": ra_ci,
                      "r_bacc": rb_, "r_bacc_ci": rb_ci})
pd.DataFrame(rows).to_csv(OUT / "within_dataset.csv", index=False)
(OUT / "within_dataset_corr.json").write_text(json.dumps(corr_rows, indent=1))
print("within-dataset done", corr_rows, flush=True)

# ---------------------------------------------------------------- 3 shared failures
corr = np.stack([(PRED[c] == y) & ~np.isnan(PRED[c]) for c in LOC9])
AW = ~corr.any(0)
CR = (PRED[CLAUDE] == y) & ~np.isnan(PRED[CLAUDE])
TASK = d.task.values
sets = [("all", ALL)] + [(f"genre:{g}", GM[g]) for g in GENRES] + \
       [(f"dataset:{x}", DS == x) for x in sorted(set(DS))] + [(f"task:{t}", TASK == t) for t in sorted(set(TASK))] + \
       [(f"genre_dataset:{g}|{x}", GM[g] & (DS == x)) for g in GENRES for x in sorted(set(DS[GM[g]]))]
rows = []
for name, m in sets:
    a = AW & m
    rows.append({"set": name, "n": int(m.sum()), "all_wrong": int(a.sum()), "all_wrong_share": float(100 * a.sum() / m.sum()),
                 "supported_share_of_all_wrong": float(100 * (y[a] == 1).mean()) if a.any() else None,
                 "all_wrong_share_supported": float(100 * (a & (y == 1)).sum() / max((m & (y == 1)).sum(), 1)),
                 "all_wrong_share_unsupported": float(100 * (a & (y == 0)).sum() / max((m & (y == 0)).sum(), 1)),
                 "claude_right_share_of_all_wrong": float(100 * CR[a].mean()) if a.any() else None})
pd.DataFrame(rows).to_csv(OUT / "shared_failures.csv", index=False)
print("shared failures done", flush=True)

# ---------------------------------------------------------------- 4 case-study candidates
want = set()
r_ = np.random.default_rng(SEED)
for g, lab in [("web", 1), ("web", 0), ("dialogue", 1), ("dialogue", 0), ("papers", 0), ("narrative", 1)]:
    idx = np.flatnonzero(AW & GM[g] & (y == lab))
    want |= set(d.id.values[r_.choice(idx, min(4, len(idx)), replace=False)])
with open(OUT / "examples.jsonl", "w") as fo:
    for line in open(ROOT / "data/benchmark_v2/natural_20261116.jsonl"):
        r = json.loads(line)
        if r["id"] in want:
            i_ = int(np.flatnonzero(d.id.values == r["id"])[0])
            r["decisions"] = {NAMEALL[c]: (None if np.isnan(PRED[c][i_]) else int(PRED[c][i_])) for c in VER10}
            r["label"] = int(y[i_])
            fo.write(json.dumps(r) + "\n")
print("done", flush=True)

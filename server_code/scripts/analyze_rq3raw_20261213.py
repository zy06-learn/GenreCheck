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


# ================================================================== RQ3 raw values behind the losses (2026-12-13)
# Appended to lines 1-183 of the final RQ1 analysis. Usage (project root):
#   python -u scripts/analyze_rq3raw_20261213.py results/rq1_natural_20261203 results/rq3raw_20261213
# Point values only, same rules as the RQ3 analysis: for every ordered pair, the BAcc (x100) on A and on B (shared
# bins, B weights) of every main verifier, the B-value of the verifier best on A and of the best on B, the chosen
# verifier's BAcc on B with B's own OOF threshold and with A's threshold, and for profile matching the B-values (common
# set, shared bins) of every main verifier. Outputs: transfer_raw.csv, matching_raw.csv
import itertools
ROOT = TAB.parent.parent
VER10 = [c for c, _ in VER]
LOC9 = [c for c in VER10 if c not in API]
NAMEALL = dict(NAMES)
BIN = d.src_bin.values
SC, PRED = {}, {}
for c in VER10:
    sv = d[c].values.astype(float)
    ok = ~np.isnan(sv)
    SC[c] = sv
    PRED[c] = np.where(ok, (sv >= 0.5).astype(float), np.nan) if info[c]["binary"] else oof_decisions(sv, ok)


def bacc_p(pred, m):
    m = m & ~np.isnan(pred)
    p, yy = pred[m] == 1, y[m]
    return 50 * (p[yy == 1].mean() + (~p[yy == 0]).mean())


QC = {c: {k: bacc_p(PRED[c], CELL[k]) for k in ELIG} for c in VER10}
QG = {c: {g: bacc_p(PRED[c], GM[g]) for g in GENRES} for c in VER10}


def shared(a, b):
    return [x for x in BINS if (a, x) in ELIG and (b, x) in ELIG]


def own_oof(c, m):
    s = SC[c]
    pred = np.full(len(s), np.nan)
    ok = m & ~np.isnan(s)
    for k in range(K):
        fit, app = ok & (fold != k), ok & (fold == k)
        if app.any() and fit.any():
            pred[app] = s[app] >= best_threshold(s[fit], y[fit])
    return bacc_p(pred, m)


rows = []
for A, Bg in itertools.permutations(GENRES, 2):
    bins = shared(A, Bg)
    if bins:
        nb = np.array([CELL[(Bg, x)].sum() for x in bins], float)
        wts = nb / nb.sum()
        va = {c: float(sum(w * QC[c][(A, x)] for x, w in zip(bins, wts))) for c in VER10}
        vb = {c: float(sum(w * QC[c][(Bg, x)] for x, w in zip(bins, wts))) for c in VER10}
        mA = GM[A] & np.isin(BIN, bins); mB = GM[Bg] & np.isin(BIN, bins)
    else:
        va = {c: float(QG[c][A]) for c in VER10}; vb = {c: float(QG[c][Bg]) for c in VER10}
        mA, mB = GM[A], GM[Bg]
    r = {"A": A, "B": Bg}
    for nm, cands in [("main", VER10), ("local", LOC9)]:
        sa = max(cands, key=lambda c: va[c]); sb = max(cands, key=lambda c: vb[c])
        r.update({f"{nm}_A_best": NAMEALL[sa], f"{nm}_A_best_on_A": va[sa], f"{nm}_A_best_on_B": vb[sa],
                  f"{nm}_B_best": NAMEALL[sb], f"{nm}_B_best_on_B": vb[sb]})
    sa = max(VER10, key=lambda c: va[c])
    if not info[sa]["binary"]:
        okA = mA & ~np.isnan(SC[sa])
        thrA = best_threshold(SC[sa][okA], y[okA])
        r["thr_own_B"] = float(own_oof(sa, mB))
        r["thr_from_A_B"] = float(bacc_p(np.where(np.isnan(SC[sa]), np.nan, (SC[sa] >= thrA).astype(float)), mB))
    for c in VER10:
        r[f"B:{NAMEALL[c]}"] = vb[c]
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "transfer_raw.csv", index=False)

dm = pd.read_csv(ROOT / "results/rq2_dimensions_20261204/dimensions.csv")
i2 = pd.read_csv(ROOT / "results/rq2_i2_context_v2_full_20261209/i2_context.csv")
i3 = pd.read_csv(ROOT / "results/rq2_i3_numbers_v3_20261209/i3_numbers.csv")
Xd = d[["id"]].merge(dm[["id", "L1a_share"]], on="id", how="left") \
    .merge(i2[["id", "I2_tgt"]], on="id", how="left").merge(i3[["id", "I3_src"]], on="id", how="left")
DEC = Xd.L1a_share.notna().values & Xd.I2_tgt.notna().values & Xd.I3_src.notna().values
rows = []
for A, Bg in itertools.permutations(GENRES, 2):
    bins = shared(A, Bg)
    if not bins:
        continue
    mA = DEC & GM[A] & np.isin(BIN, bins); mB = DEC & GM[Bg] & np.isin(BIN, bins)
    if mA.sum() < 200 or mB.sum() < 200:
        continue
    rows.append({"A": A, "B": Bg, **{f"B:{NAMEALL[c]}": float(bacc_p(PRED[c], mB)) for c in VER10}})
pd.DataFrame(rows).to_csv(OUT / "matching_raw.csv", index=False)
print("done", flush=True)

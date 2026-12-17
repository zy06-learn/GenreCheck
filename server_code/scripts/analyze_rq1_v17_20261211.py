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


# ------------------------------------------------------------------ per verifier, per group: point + bootstrap
SUMM = d.task.isin(["summary", "topic_summary"]).values
TASKS = ["summ", "qa"]
TM = {"summ": SUMM, "qa": (d.task == "qa").values}
GROUPS = {"all": ALL, **{f"t:{t}": TM[t] for t in TASKS},
          **{f"rs:{g}": SUMM & ~GM[g] for g in GENRES if g != "web"}, **{f"g:{g}": GM[g] for g in GENRES}, **{f"r:{g}": REST[g] for g in GENRES},
          **{f"c:{g}|{b}": CELL[(g, b)] for (g, b) in ELIG}}
CELLKEY = (d.genre + "|" + d.src_bin).values


def latency_mask(c, m):
    """target-weighted mean of the timed genre x length cell latencies"""
    keys, counts = np.unique(CELLKEY[m], return_counts=True)
    lv = [latency(c, [k.split("|")[0]], [k.split("|")[1]]) for k in keys]
    return float(np.sum([l * n for l, n in zip(lv, counts)]) / counts.sum())


LATG = lambda c: {**{f"t:{t}": latency_mask(c, TM[t]) for t in TASKS},
                  **{f"rs:{g}": latency_mask(c, SUMM & ~GM[g]) for g in GENRES if g != "web"},
                  "all": latency(c), **{f"g:{g}": latency(c, [g]) for g in GENRES},
                  **{f"r:{g}": latency(c, [x for x in GENRES if x != g]) for g in GENRES},
                  **{f"c:{g}|{b}": latency(c, [g], [b]) for (g, b) in ELIG}}
R = {}  # c -> group -> dict(point metrics, bootstrap arrays)
cov = {}
for c, name in VER:
    s = d[c].values.astype(float)
    ok = ~np.isnan(s)
    binary = info[c]["binary"]
    pred = np.where(ok, (s >= 0.5).astype(float), np.nan) if binary else oof_decisions(s, ok)
    lat = {} if c in API else LATG(c)
    R[c] = {}
    for gname, m in GROUPS.items():
        tpr, tnr, tpr_b, tnr_b = rates(pred, m)
        r = {"bacc": (tpr + tnr) / 2, "fnr": 1 - tpr, "fpr": 1 - tnr, "lat": lat.get(gname),
             "b_bacc": (tpr_b + tnr_b) / 2, "b_fnr": 1 - tpr_b, "b_fpr": 1 - tnr_b,
             "coverage": float(ok[m].mean())}
        fail_wrong = np.where(ok, pred, 1 - y)
        r["bacc_fail_wrong"] = float(0.5 * ((fail_wrong[m & (y == 1)] == 1).mean() + (fail_wrong[m & (y == 0)] == 0).mean()))
        if not binary:
            r["auroc"], r["b_auroc"] = auroc(s, m)
        R[c][gname] = r
    print(name, f"BAcc {R[c]['all']['bacc']:.3f}", flush=True)

# ------------------------------------------------------------------ efficiency score E
LOC = [c for c, _ in VER if c not in API]
mb = np.mean([np.log(R[c]["all"]["bacc"]) for c in LOC]); sb = np.std([np.log(R[c]["all"]["bacc"]) for c in LOC])
ml = np.mean([np.log(R[c]["all"]["lat"]) for c in LOC]); sl = np.std([np.log(R[c]["all"]["lat"]) for c in LOC])
for c in LOC:
    for r in R[c].values():  # "E" holds log2 E = z(ln BAcc) - z(ln L) until output
        zt = (np.log(r["lat"]) - ml) / sl
        r["E"], r["b_E"] = float((np.log(r["bacc"]) - mb) / sb - zt), (np.log(r["b_bacc"]) - mb) / sb - zt
METRICS = ["auroc", "bacc", "fnr", "fpr", "lat", "E"]
NAME = dict(VER)


def val(c, g, m):
    return R[c][g].get(m)


def boot(c, g, m):
    return R[c][g].get("b_" + m)


# ------------------------------------------------------------------ overall
rows = []
for c, name in VER:
    r = R[c]["all"]
    row = {"config": c, "verifier": name, "api": c in API, "binary": info[c]["binary"], "coverage": r["coverage"],
           "bacc_fail_wrong": r["bacc_fail_wrong"]}
    for m in METRICS:
        row[m] = val(c, "all", m)
        b = boot(c, "all", m)
        if b is not None:
            row[m + "_lo"], row[m + "_hi"] = ci(b)
    rows.append(row)
overall = pd.DataFrame(rows)
overall.to_csv(OUT / "overall.csv", index=False)

# ------------------------------------------------------------------ genre gaps (genre minus all other genres)
rows = []
for c, name in VER:
    for g in GENRES:
        row = {"config": c, "verifier": name, "genre": g, "coverage": R[c][f"g:{g}"]["coverage"],
               "bacc_fail_wrong": R[c][f"g:{g}"]["bacc_fail_wrong"]}
        for m in METRICS:
            a, b = val(c, f"g:{g}", m), val(c, f"r:{g}", m)
            row[m], row[m + "_rest"] = a, b
            row["d_" + m] = None if a is None or b is None else a - b
            ba, bb = boot(c, f"g:{g}", m), boot(c, f"r:{g}", m)
            if ba is not None:
                dd = ba - bb
                row["d_" + m + "_lo"], row["d_" + m + "_hi"] = ci(dd)
                row["d_" + m + "_sig"] = sig(dd)
        lo, hi = ci(boot(c, f"g:{g}", "bacc"))
        row["at_chance"] = bool(lo <= 0.5 <= hi)
        if row["lat"] is not None:
            row["lat_ratio"] = row["lat"] / row["lat_rest"]
        rows.append(row)
gaps = pd.DataFrame(rows)
gaps.to_csv(OUT / "genre_gaps.csv", index=False)

rows = []
for g in GENRES:
    x = gaps[gaps.genre == g]
    low_b = int(((x.d_bacc < 0) & x.d_bacc_sig).sum())
    xa = x[x.d_auroc.notna()]
    row = {"genre": g, "n_verifiers": len(x), "bacc_lower": low_b, "bacc_higher": int(((x.d_bacc > 0) & x.d_bacc_sig).sum()),
           "auroc_n": len(xa), "auroc_lower": int(((xa.d_auroc < 0) & xa.d_auroc_sig.astype(bool)).sum()),
           "uniform_failure": low_b == len(x), "at_chance": int(x.at_chance.sum()),
           "at_chance_verifiers": ", ".join(x[x.at_chance].verifier)}
    for m in METRICS:
        row["median_d_" + m] = float(x["d_" + m].median())
    row["median_lat_ratio"] = float(x.lat_ratio.median())
    rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "genre_summary.csv", index=False)

# ------------------------------------------------------------------ equal length
rows, lrows = [], []
for c, name in VER:
    for (g, b) in ELIG:
        row = {"config": c, "verifier": name, "genre": g, "bin": b, "n": int(CELL[(g, b)].sum()),
               "unsupported": int((y[CELL[(g, b)]] == 0).sum()), "comparable": (g, b) in COMP}
        for m in METRICS:
            row[m] = val(c, f"c:{g}|{b}", m)
        rows.append(row)
    for g in GENRES:
        cells = [k for k in COMP if k[0] == g]
        row = {"config": c, "verifier": name, "genre": g, "cells": len(cells), "bins": " ".join(k[1] for k in cells)}
        for m in METRICS:
            if not cells or val(c, f"c:{cells[0][0]}|{cells[0][1]}", m) is None:
                row[m], row["d_" + m] = None, None
                continue
            vals, refs, bvals, brefs = [], [], [], []
            for (gg, bb) in cells:
                others = [k for k in ELIG if k[1] == bb and k[0] != gg]
                vals.append(val(c, f"c:{gg}|{bb}", m))
                refs.append(np.mean([val(c, f"c:{k[0]}|{k[1]}", m) for k in others]))
                if boot(c, f"c:{gg}|{bb}", m) is not None:
                    bvals.append(boot(c, f"c:{gg}|{bb}", m))
                    brefs.append(np.mean([boot(c, f"c:{k[0]}|{k[1]}", m) for k in others], 0))
            row[m] = float(np.mean(vals))
            row["d_" + m] = float(np.mean(vals) - np.mean(refs))
            if bvals:
                bv, dd = np.mean(bvals, 0), np.mean(bvals, 0) - np.mean(brefs, 0)
                row["b_" + m] = bv
                row["d_" + m + "_lo"], row["d_" + m + "_hi"] = ci(dd)
                row["d_" + m + "_sig"] = sig(dd)
        lrows.append(row)
pd.DataFrame(rows).to_csv(OUT / "length_cells.csv", index=False)
lgaps = pd.DataFrame(lrows)
lgaps.drop(columns=[k for k in lgaps.columns if k.startswith("b_")]).to_csv(OUT / "length_gaps.csv", index=False)

# ------------------------------------------------------------------ task split
M5 = ["auroc", "bacc", "fnr", "fpr", "lat", "E"]
rows = []
for c, name in VER:
    for t in TASKS:
        row = {"config": c, "verifier": name, "task": t, "n": int(TM[t].sum()), "coverage": R[c][f"t:{t}"]["coverage"]}
        for m in M5:
            row[m] = val(c, f"t:{t}", m)
            b = boot(c, f"t:{t}", m)
            if b is not None:
                row[m + "_lo"], row[m + "_hi"] = ci(b)
        rows.append(row)
pd.DataFrame(rows).to_csv(OUT / "task.csv", index=False)
rows = []
for c, name in VER:
    for g in [x for x in GENRES if x != "web"]:
        row = {"config": c, "verifier": name, "genre": g}
        for m in M5:
            a, b = val(c, f"g:{g}", m), val(c, f"rs:{g}", m)
            row[m], row[m + "_rest"] = a, b
            row["d_" + m] = None if a is None or b is None else a - b
            ba, bb = boot(c, f"g:{g}", m), boot(c, f"rs:{g}", m)
            if ba is not None:
                row["d_" + m + "_lo"], row["d_" + m + "_hi"] = ci(ba - bb)
                row["d_" + m + "_sig"] = sig(ba - bb)
        rows.append(row)
pd.DataFrame(rows).to_csv(OUT / "genre_gaps_summ.csv", index=False)

# ------------------------------------------------------------------ rankings
def setting_values(setting, m, cs):
    """point values and bootstrap arrays for verifiers cs in a setting"""
    if setting == "natural":
        return {c: val(c, "all", m) for c in cs}, {c: boot(c, "all", m) for c in cs}
    kind, g = setting.split(":")
    if kind == "genre":
        return {c: val(c, f"g:{g}", m) for c in cs}, {c: boot(c, f"g:{g}", m) for c in cs}
    x = lgaps[(lgaps.genre == g)].set_index("config")
    return ({c: x.loc[c, m] for c in cs if c in x.index and pd.notna(x.loc[c, m])},
            {c: x.loc[c, "b_" + m] for c in cs if c in x.index and isinstance(x.loc[c, "b_" + m], np.ndarray)})


rrows, vrows = [], []
SETTINGS = [f"genre:{g}" for g in GENRES] + [f"length:{g}" for g in GENRES]
for m, cs in [("bacc", [c for c, _ in VER]), ("auroc", [c for c, _ in VER if not info[c]["binary"]]), ("E", LOC)]:
    nat, _ = setting_values("natural", m, cs)
    for st in SETTINGS:
        pv, bv = setting_values(st, m, cs)
        common = [c for c in cs if c in pv and c in bv]
        if len(common) < 3:
            continue
        tau = kendalltau([nat[c] for c in common], [pv[c] for c in common]).statistic
        nrev = 0
        for a, b in combinations(common, 2):
            hi_, lo_ = (a, b) if nat[a] > nat[b] else (b, a)
            share = float(np.mean(bv[hi_] > bv[lo_]))
            if share <= 0.025:
                nrev += 1
                vrows.append({"metric": m, "setting": st, "natural_higher": NAME[hi_], "natural_lower": NAME[lo_],
                              "config_higher": hi_, "share_order_holds": share})
        top_nat = max(common, key=lambda c: nat[c])
        top_set = max(common, key=lambda c: pv[c])
        rrows.append({"metric": m, "setting": st, "n": len(common), "tau": float(tau), "sig_reversals": nrev,
                      "natural_top": NAME[top_nat], "setting_top": NAME[top_set],
                      "natural_top_rank_here": 1 + sorted(common, key=lambda c: -pv[c]).index(top_nat)})
rank = pd.DataFrame(rrows)
rank.to_csv(OUT / "rankings.csv", index=False)
rev = pd.DataFrame(vrows, columns=["metric", "setting", "natural_higher", "natural_lower", "config_higher", "share_order_holds"])
rev.to_csv(OUT / "reversals.csv", index=False)

# ------------------------------------------------------------------ transfer per verifier-genre (at equal length)
trows = []
for c, name in VER:
    for g in GENRES:
        x = lgaps[(lgaps.config == c) & (lgaps.genre == g)].iloc[0]
        if x.cells == 0:
            trows.append({"config": c, "verifier": name, "genre": g, "status": "n/a"}); continue
        bacc_low = bool(x.get("d_bacc_sig", False) and x.d_bacc < 0)
        auroc_low = bool(pd.notna(x.get("d_auroc")) and x.get("d_auroc_sig", False) and x.d_auroc < 0)
        e_low = bool(c not in API and x.get("d_E_sig", False) and x.d_E < 0)
        drop = rev[(rev.setting == f"length:{g}") & (rev.config_higher == c)]
        status = "transfer" if not (bacc_low or auroc_low or e_low or len(drop)) else "fail"
        trows.append({"config": c, "verifier": name, "genre": g, "status": status, "bacc_lower": bacc_low,
                      "auroc_lower": auroc_low, "E_lower": e_low, "falls_below": "; ".join(sorted(set(drop.natural_lower))) if len(drop) else ""})
transfer = pd.DataFrame(trows)
transfer.to_csv(OUT / "transfer.csv", index=False)

num = {"analysis_targets": int(len(d)), "unsupported": int((y == 0).sum()), "verifiers": [n for _, n in VER],
       "efficiency_constants": {"ln_bacc_mean": mb, "ln_bacc_sd": sb, "ln_latency_mean": ml, "ln_latency_sd": sl,
                                "local_verifiers": len(LOC)},
       "eligible_cells": [f"{g}|{b}" for g, b in ELIG], "comparable_cells": [f"{g}|{b}" for g, b in COMP],
       "transfer_counts": transfer.status.value_counts().to_dict(),
       "uniform_failure_genres": summary[summary.uniform_failure].genre.tolist(),
       "uniform_failure_genres_equal_length": [
           g for g in GENRES
           if len(transfer[(transfer.genre == g) & (transfer.status != "n/a")]) > 0
           and bool((transfer[(transfer.genre == g) & (transfer.status != "n/a")][["bacc_lower", "auroc_lower"]]
                     .any(axis=1)).all())]}
(OUT / "numbers.json").write_text(json.dumps(num, indent=1, default=float))
print(json.dumps(num["transfer_counts"]), "uniform:", num["uniform_failure_genres"])
print("done ->", OUT)

# ------------------------------------------------------------------ log2 E -> E (values and gaps become ratios)
for f in ["overall.csv", "genre_gaps.csv", "genre_summary.csv", "length_cells.csv", "length_gaps.csv", "task.csv",
          "genre_gaps_summ.csv"]:
    x = pd.read_csv(OUT / f)
    for col in [k for k in x.columns if k in ("E", "E_lo", "E_hi", "E_rest", "d_E", "d_E_lo", "d_E_hi", "median_d_E",
                                              "E_summary", "E_topic")]:
        x[col] = np.exp2(x[col])
    x.to_csv(OUT / f, index=False)
print("E converted to ratio scale")

# ------------------------------------------------------------------ v11: efficiency split (log E ratio = quality + time)
LN2 = np.log(2)
rows = []
raw = pd.read_csv(OUT / "genre_gaps.csv")
for _, r in raw[raw.lat.notna()].iterrows():
    q = LN2 / sb * np.log(r.bacc / r.bacc_rest)
    t = -LN2 / sl * np.log(r.lat / r.lat_rest)
    rows.append({"setting": "no_length_control", "config": r.config, "verifier": r.verifier, "genre": r.genre,
                 "E_ratio": float(np.exp(q + t)), "Q_part": float(np.exp(q)), "T_part": float(np.exp(t)),
                 "check_d_E": float(r.d_E)})
cells = pd.read_csv(OUT / "length_cells.csv")
cells = cells[cells.comparable & cells.lat.notna()]
for (c, v), dv in cells.groupby(["config", "verifier"]):
    acc = {}
    for b, d in dv.groupby("bin"):
        for _, r in d.iterrows():
            o = d[d.genre != r.genre]
            if len(o) == 0:
                continue
            q = LN2 / sb * (np.log(r.bacc) - np.log(o.bacc).mean())
            t = -LN2 / sl * (np.log(r.lat) - np.log(o.lat).mean())
            acc.setdefault(r.genre, []).append((q, t))
    lg = pd.read_csv(OUT / "length_gaps.csv").set_index(["config", "genre"])
    for g, qt in acc.items():
        q, t = np.mean([a for a, _ in qt]), np.mean([b for _, b in qt])
        rows.append({"setting": "equal_length", "config": c, "verifier": v, "genre": g,
                     "E_ratio": float(np.exp(q + t)), "Q_part": float(np.exp(q)), "T_part": float(np.exp(t)),
                     "check_d_E": float(lg.loc[(c, g), "d_E"])})
sp = pd.DataFrame(rows)
assert (sp.E_ratio - sp.check_d_E).abs().max() < 1e-9, "split does not reproduce d_E"
sp.drop(columns="check_d_E").to_csv(OUT / "efficiency_split.csv", index=False)
print("efficiency split written; identity holds")

# ================================================================== v12 (2026-12-11) additions
# Result 2 genre table (AUROC, BAcc, FNR, FPR, time per 1K tokens), Result 3 tasks at <=512 tokens with latency,
# Result 4 ranking table with latency, Result 5 compute return (slopes, frontier, budget selection, method ladders).
# Qwen3.5-0.8B is excluded from every v12 pool: 12% of its replies run >= 500 tokens and 11.7% are unparsed, so its
# latency reflects runaway generation (checked 2026-12-11).
# the v11 efficiency-split loop rebinds d; reload the analysis set (same order)
d = pd.read_csv(TAB / "targets.csv")
d = d[d.noncheckable == 0].reset_index(drop=True)
assert len(d) == len(y) and (d.faithful.values.astype(int) == y).all()
NAMEALL = dict(NAMES)
QM = ["auroc", "bacc", "fnr", "fpr"]
EXCL = {"judge-qwen3.5-0.8b-aggrefact"}
POOL = [c for f, cs in FAMILY.items() for c in cs if c in info and c not in API and c not in EXCL]
dfull = pd.read_csv(TAB / "targets.csv")
TOK = dfull.groupby(["genre", "src_bin"]).src_tokens.mean().to_dict()

Q = {}  # c -> key -> {m: (point, boot)} ; keys: "all", ("cell", g, b), ("tb", task)


def metrics_on(c, s, ok, pred, m):
    tpr, tnr, tpr_b, tnr_b = rates(pred, m)
    out = {"bacc": ((tpr + tnr) / 2, (tpr_b + tnr_b) / 2), "fnr": (1 - tpr, 1 - tpr_b), "fpr": (1 - tnr, 1 - tnr_b),
           "cov": float(ok[m].mean())}
    if not info[c]["binary"]:
        a, ab = auroc(s, m)
        out["auroc"] = (a, ab)
    return out


TB = {"summ": SUMM & (d.src_bin == "<=512").values, "qa": TM["qa"] & (d.src_bin == "<=512").values}
for c in POOL + ["judge-claude-sonnet-5.5-conf"]:
    s = d[c].values.astype(float)
    ok = ~np.isnan(s)
    pred = np.where(ok, (s >= 0.5).astype(float), np.nan) if info[c]["binary"] else oof_decisions(s, ok)
    Q[c] = {"all": metrics_on(c, s, ok, pred, ALL)}
    for (g, b) in ELIG:
        Q[c][("cell", g, b)] = metrics_on(c, s, ok, pred, CELL[(g, b)])
    for t, m in TB.items():
        Q[c][("tb", t)] = metrics_on(c, s, ok, pred, m)
    print("v12 pool", NAMEALL[c], flush=True)


def lat_cell(c, g, b):
    return None if c in API else latency(c, [g], [b])


def eq(c, g, m):
    """equal-length genre value and rest value (point, boot), as in length_gaps; m may be 'loglat'"""
    cells = [k for k in COMP if k[0] == g]
    gv, rv, gb, rb = [], [], [], []
    for (gg, bb) in cells:
        others = [k for k in ELIG if k[1] == bb and k[0] != gg]
        if m == "loglat":
            gv.append(np.log2(lat_cell(c, gg, bb)))
            rv.append(np.mean([np.log2(lat_cell(c, *k)) for k in others]))
        else:
            gv.append(Q[c][("cell", gg, bb)][m][0]); gb.append(Q[c][("cell", gg, bb)][m][1])
            rv.append(np.mean([Q[c][("cell",) + k][m][0] for k in others]))
            rb.append(np.mean([Q[c][("cell",) + k][m][1] for k in others], 0))
    if m == "loglat":
        return float(np.mean(gv)), None, float(np.mean(rv)), None
    return float(np.mean(gv)), np.mean(gb, 0), float(np.mean(rv)), np.mean(rb, 0)


def setting_q(c, st, m):
    """(point, boot) quality and log2 latency for a setting: 'all' or genre (genre side) or 'rest:g'"""
    if st == "all":
        if m == "loglat":
            return float(np.log2(latency(c))), None
        return Q[c]["all"][m]
    g = st.split(":")[-1]
    pg, bg, pr, br = eq(c, g, m)
    return (pg, bg) if not st.startswith("rest:") else (pr, br)


def ols(x, Y):
    """slope of Y (n_cfg or B x n_cfg) on x"""
    xc = x - x.mean()
    return (Y - Y.mean(-1, keepdims=True)) @ xc / (xc @ xc)


def rankcorr(x, Y):
    rx = np.argsort(np.argsort(x)).astype(float)
    Yr = np.argsort(np.argsort(Y, -1), -1).astype(float)
    rx = rx - rx.mean(); Yr = Yr - Yr.mean(-1, keepdims=True)
    return (Yr @ rx) / np.sqrt((Yr ** 2).sum(-1) * (rx @ rx))


def frontier(cfgs, x, q, higher=True):
    o = np.argsort(x); best = -np.inf; f = []
    for i in o:
        v = q[i] if higher else -q[i]
        if v > best:
            f.append(cfgs[i]); best = v
    return f


SETTINGS5 = ["all"] + GENRES
LOCX = [c for c in LOC]                       # 9 selected local verifiers
LOCX_NR = [c for c in LOCX if c != "lex-rougeL-p"]
rows, frows = [], []
for setname, cfgs in [("cross_method", LOCX), ("cross_method_no_rougeL", LOCX_NR)]:
    for st in SETTINGS5:
        x = np.array([setting_q(c, st, "loglat")[0] for c in cfgs])
        xr = None if st == "all" else np.array([setting_q(c, "rest:" + st, "loglat")[0] for c in cfgs])
        for m in QM:
            qp = 100 * np.array([setting_q(c, st, m)[0] for c in cfgs])
            qb = 100 * np.stack([setting_q(c, st, m)[1] for c in cfgs], 1)
            sp, sbt = float(ols(x, qp)), ols(x, qb)
            rp, rbt = float(rankcorr(x, qp)), rankcorr(x, qb)
            row = {"pool": setname, "setting": st, "metric": m, "n_cfg": len(cfgs), "slope": sp,
                   "slope_lo": ci(sbt)[0], "slope_hi": ci(sbt)[1], "spearman": rp,
                   "spearman_lo": ci(rbt)[0], "spearman_hi": ci(rbt)[1]}
            if st != "all":
                qrp = 100 * np.array([setting_q(c, "rest:" + st, m)[0] for c in cfgs])
                qrb = 100 * np.stack([setting_q(c, "rest:" + st, m)[1] for c in cfgs], 1)
                srp, srb = float(ols(xr, qrp)), ols(xr, qrb)
                row.update({"slope_rest": srp, "d_slope": sp - srp, "d_slope_lo": ci(sbt - srb)[0],
                            "d_slope_hi": ci(sbt - srb)[1], "d_slope_sig": sig(sbt - srb)})
            if setname == "cross_method":
                fr = frontier(cfgs, x, qp, higher=(m in ("auroc", "bacc")))
                idx = [cfgs.index(c) for c in fr]
                if len(idx) >= 2:
                    fs, fsb = float(ols(x[idx], qp[idx])), ols(x[idx], qb[:, idx])
                    row.update({"frontier_slope": fs, "frontier_slope_lo": ci(fsb)[0], "frontier_slope_hi": ci(fsb)[1]})
                frows.append({"setting": st, "metric": m, "frontier": " > ".join(NAMEALL[c] for c in fr),
                              "frontier_latency_ms": " > ".join(f"{2 ** x[cfgs.index(c)]:.0f}" for c in fr)})
            rows.append(row)
pd.DataFrame(rows).to_csv(OUT / "compute_return_slopes.csv", index=False)
pd.DataFrame(frows).to_csv(OUT / "compute_return_frontier.csv", index=False)

# method ladders: within a method, from its cheapest to its most expensive configuration
lrows2, vrows = [], []
for f, cs in FAMILY.items():
    cs = [c for c in cs if c in POOL]
    for c in cs:
        for st in SETTINGS5:
            r = {"family": f, "config": c, "verifier": NAMEALL[c], "setting": st,
                 "latency_ms": float(2 ** setting_q(c, st, "loglat")[0]),
                 "coverage": Q[c]["all"]["cov"]}
            for m in QM:
                r[m] = 100 * setting_q(c, st, m)[0]
            vrows.append(r)
    if len(cs) < 2:
        continue
    for st in SETTINGS5:
        x = np.array([setting_q(c, st, "loglat")[0] for c in cs])
        for m in QM:
            qp = 100 * np.array([setting_q(c, st, m)[0] for c in cs])
            qb = 100 * np.stack([setting_q(c, st, m)[1] for c in cs], 1)
            sp, sbt = float(ols(x, qp)), ols(x, qb)
            row = {"family": f, "configs": " < ".join(NAMEALL[c] for c in sorted(cs, key=lambda c: latency(c))),
                   "setting": st, "metric": m, "slope_per_doubling": sp, "lo": ci(sbt)[0], "hi": ci(sbt)[1]}
            if st != "all":
                xr = np.array([setting_q(c, "rest:" + st, "loglat")[0] for c in cs])
                qrp = 100 * np.array([setting_q(c, "rest:" + st, m)[0] for c in cs])
                qrb = 100 * np.stack([setting_q(c, "rest:" + st, m)[1] for c in cs], 1)
                srp, srb = float(ols(xr, qrp)), ols(xr, qrb)
                row.update({"slope_rest": srp, "d_slope": sp - srp, "d_lo": ci(sbt - srb)[0], "d_hi": ci(sbt - srb)[1],
                            "d_sig": sig(sbt - srb)})
            if f == "Qwen judge":
                params = np.log2(np.array([{"judge-qwen3.5-2b-aggrefact": 2, "judge-qwen3.5-4b-aggrefact": 4,
                                            "judge-qwen3.5-9b-aggrefact": 9}[c] for c in cs], float))
                ps, psb = float(ols(params, qp)), ols(params, qb)
                row.update({"slope_per_param_doubling": ps, "param_lo": ci(psb)[0], "param_hi": ci(psb)[1]})
                if st != "all":
                    dpb = psb - ols(params, qrb)
                    row.update({"param_slope_rest": float(ols(params, qrp)), "param_d": ps - float(ols(params, qrp)),
                                "param_d_lo": ci(dpb)[0], "param_d_hi": ci(dpb)[1], "param_d_sig": sig(dpb)})
            lrows2.append(row)
pd.DataFrame(lrows2).to_csv(OUT / "ladder_slopes.csv", index=False)

# endpoint ladders: quality gain from the cheaper to the more expensive configuration of one method, and its latency ratio
LADDER = {"AlignScore": ("alignscore-base", "alignscore-large"), "MiniCheck": ("minicheck-rbta", "minicheck-bespoke7b"),
          "FactCC": ("factcc-official", "factcc-chunked"), "Qwen judge": ("judge-qwen3.5-2b-aggrefact", "judge-qwen3.5-9b-aggrefact")}
erows = []
for f, (lo_c, hi_c) in LADDER.items():
    for st in SETTINGS5:
        lr = float(2 ** (setting_q(hi_c, st, "loglat")[0] - setting_q(lo_c, st, "loglat")[0]))
        for m in QM:
            gp = 100 * (setting_q(hi_c, st, m)[0] - setting_q(lo_c, st, m)[0])
            gb = 100 * (setting_q(hi_c, st, m)[1] - setting_q(lo_c, st, m)[1])
            row = {"family": f, "from": NAMEALL[lo_c], "to": NAMEALL[hi_c], "setting": st, "metric": m,
                   "latency_ratio": lr, "gain": gp, "gain_lo": ci(gb)[0], "gain_hi": ci(gb)[1], "gain_sig": sig(gb)}
            if st != "all":
                rp = 100 * (setting_q(hi_c, "rest:" + st, m)[0] - setting_q(lo_c, "rest:" + st, m)[0])
                rb = 100 * (setting_q(hi_c, "rest:" + st, m)[1] - setting_q(lo_c, "rest:" + st, m)[1])
                row.update({"gain_rest": rp, "d_gain": gp - rp, "d_lo": ci(gb - rb)[0], "d_hi": ci(gb - rb)[1],
                            "d_sig": sig(gb - rb),
                            "latency_ratio_rest": float(2 ** (setting_q(hi_c, "rest:" + st, "loglat")[0] - setting_q(lo_c, "rest:" + st, "loglat")[0]))})
            erows.append(row)
pd.DataFrame(erows).to_csv(OUT / "ladder_endpoints.csv", index=False)
pd.DataFrame(vrows).to_csv(OUT / "ladder_values.csv", index=False)

# budget selection: choose on the whole benchmark among configurations whose overall latency fits the budget
brows = []
for budget in [100, 500, 1500, None]:
    allowed = [c for c in POOL if budget is None or latency(c) <= budget]
    for m in ["bacc", "auroc"]:
        chosen = max(allowed, key=lambda c: Q[c]["all"][m][0])
        for g in GENRES:
            if not [k for k in COMP if k[0] == g]:
                continue
            vals = {c: eq(c, g, m) for c in allowed}
            best = max(allowed, key=lambda c: vals[c][0])
            loss_b = 100 * (vals[best][1] - vals[chosen][1])
            lo, hi = ci(loss_b)
            brows.append({"budget_ms": budget if budget else "none", "metric": m, "n_allowed": len(allowed),
                          "chosen_on_all": NAMEALL[chosen], "genre": g, "best_in_genre": NAMEALL[best],
                          "best_latency_ms_in_genre": float(np.mean([lat_cell(best, *k) for k in COMP if k[0] == g])),
                          "chosen_latency_ms_in_genre": float(np.mean([lat_cell(chosen, *k) for k in COMP if k[0] == g])),
                          "loss": 100 * (vals[best][0] - vals[chosen][0]), "loss_lo": lo, "loss_hi": hi,
                          "transfers": bool(hi < 2.0)})
pd.DataFrame(brows).to_csv(OUT / "budget_selection.csv", index=False)

# Result 2: genre table at equal length (median over the RQ1 verifiers) and time per 1K source tokens
grows = []
for g in GENRES:
    x = lgaps[(lgaps.genre == g) & (lgaps.cells > 0)]
    if not len(x):
        continue
    cells = [k for k in COMP if k[0] == g]
    row = {"genre": g, "bins": " ".join(k[1] for k in cells), "targets": int(sum(CELL[k].sum() for k in cells))}
    for m in QM:
        xm = x[x[m].notna()]
        worse = (xm["d_" + m] < 0) if m in ("auroc", "bacc") else (xm["d_" + m] > 0)
        better = ~worse & (xm["d_" + m] != 0)
        sg = xm["d_" + m + "_sig"].astype(bool)
        row.update({m: 100 * float(xm[m].median()), "d_" + m: 100 * float(xm["d_" + m].median()),
                    m + "_worse": int((worse & sg).sum()), m + "_better": int((better & sg).sum()), m + "_n": len(xm)})
    per, raw = [], []
    for c in LOC:
        lp, lr = [], []
        for (gg, bb) in cells:
            others = [k for k in ELIG if k[1] == bb and k[0] != gg]
            pk = lambda k: lat_cell(c, *k) / TOK[k] * 1000
            lp.append(np.log(pk((gg, bb))) - np.mean([np.log(pk(k)) for k in others]))
            lr.append(np.log(lat_cell(c, gg, bb)) - np.mean([np.log(lat_cell(c, *k)) for k in others]))
        per.append(np.exp(np.mean(lp))); raw.append(np.exp(np.mean(lr)))
    row.update({"time_per_ktok_ratio_median": float(np.median(per)), "time_per_ktok_ratio_min": float(np.min(per)),
                "time_per_ktok_ratio_max": float(np.max(per)), "time_per_target_ratio_median": float(np.median(raw)),
                "mean_tokens_ratio": float(np.exp(np.mean([np.log(TOK[k]) - np.mean([np.log(TOK[o]) for o in ELIG if o[1] == k[1] and o[0] != k[0]]) for k in cells])))})
    grows.append(row)
pd.DataFrame(grows).to_csv(OUT / "genre_table.csv", index=False)
tper = []
for c in LOC:
    for g in GENRES:
        cells = [k for k in COMP if k[0] == g]
        if not cells:
            continue
        lp = []
        for (gg, bb) in cells:
            others = [k for k in ELIG if k[1] == bb and k[0] != gg]
            pk = lambda k: lat_cell(c, *k) / TOK[k] * 1000
            lp.append(np.log(pk((gg, bb))) - np.mean([np.log(pk(k)) for k in others]))
        tper.append({"verifier": NAMEALL[c], "genre": g, "time_per_ktok_ratio": float(np.exp(np.mean(lp)))})
pd.DataFrame(tper).to_csv(OUT / "time_per_ktok_by_verifier.csv", index=False)

# Result 3: tasks at <=512 tokens (equal length) with latency
print("tasks by genre:", d.groupby(["genre", "task"]).size().to_dict(), flush=True)
trows = []
for c, name in VER:
    row = {"config": c, "verifier": name}
    for t in ["summ", "qa"]:
        r = Q[c][("tb", t)]
        row[t + "_n"] = int(TB[t].sum())
        for m in QM:
            if m in r:
                row[f"{t}_{m}"] = 100 * r[m][0]
                row[f"{t}_{m}_lo"], row[f"{t}_{m}_hi"] = [100 * v for v in ci(r[m][1])]
        if c not in API:
            lt = latency_mask(c, TB[t])
            row[t + "_lat_ms"] = lt
            row[t + "_lat_per_ktok"] = lt / d.src_tokens.values[TB[t]].mean() * 1000
    for m in QM:
        if m in Q[c][("tb", "summ")]:
            dd = 100 * (Q[c][("tb", "qa")][m][1] - Q[c][("tb", "summ")][m][1])
            row["d_" + m] = row[f"qa_{m}"] - row[f"summ_{m}"]
            row["d_" + m + "_lo"], row["d_" + m + "_hi"] = ci(dd)
            row["d_" + m + "_sig"] = sig(dd)
    trows.append(row)
pd.DataFrame(trows).to_csv(OUT / "task_equal_length.csv", index=False)

# Result 4: ranking table with latency of the first verifier
rk = rank[rank.metric.isin(["auroc", "bacc"]) & rank.setting.str.startswith("length:")].copy()
inv = {v: k for k, v in NAME.items()}
for col in ["setting_top", "natural_top"]:
    rk[col + "_latency_ms"] = [None if inv[r[col]] in API else
                               float(lgaps[(lgaps.config == inv[r[col]]) & (lgaps.genre == r.setting.split(":")[1])].lat.iloc[0])
                               for _, r in rk.iterrows()]
rk.to_csv(OUT / "rank_table.csv", index=False)
print("v12 additions written", flush=True)

# ================================================================== v13 (2026-12-11) additions
# Gaps at equal length against the mixed benchmark (user, 2026-12-11): for a genre g and each of its comparable
# length bins b, the reference is the whole benchmark (all genres, g included, natural mixture) restricted to bin b;
# g's value and the reference are each averaged over g's bins with equal weight, and the gap is their difference.
# Also written: reference without g ("mixx") and the plain overall value ("nat"), for comparison.
NCELL = dfull[dfull.noncheckable == 0].groupby(["genre", "src_bin"]).size().to_dict()
for c, _ in VER:
    s = d[c].values.astype(float)
    ok = ~np.isnan(s)
    pred = np.where(ok, (s >= 0.5).astype(float), np.nan) if info[c]["binary"] else oof_decisions(s, ok)
    for b in BINS:
        bm = (d.src_bin == b).values
        Q[c][("bin", b)] = metrics_on(c, s, ok, pred, bm)
        for g in GENRES:
            if any(k == (g, b) for k in COMP):
                Q[c][("binx", g, b)] = metrics_on(c, s, ok, pred, bm & ~GM[g])
    print("v13 bins", NAME[c], flush=True)


def per_ktok(c, k):
    lt = lat_cell(c, *k)
    return None if lt is None else lt / TOK[k] * 1000


def mixed_per_ktok(c, b, excl=None):
    """time per 1K source tokens over all genre cells in bin b, weighted by targets (ms)"""
    num = den = 0.0
    for g in GENRES:
        if g == excl or (g, b) not in TOK or not NCELL.get((g, b)):
            continue
        lt = lat_cell(c, g, b)
        if lt is None:
            continue
        num += lt * NCELL[(g, b)]; den += TOK[(g, b)] * NCELL[(g, b)]
    return num / den * 1000


rows = []
for c, name in VER:
    for g in GENRES:
        cells = [k for k in COMP if k[0] == g]
        if not cells:
            continue
        row = {"config": c, "verifier": name, "genre": g, "bins": " ".join(k[1] for k in cells),
               "targets": int(sum(CELL[k].sum() for k in cells))}
        for m in QM:
            if m not in Q[c]["all"]:
                continue
            gp = np.mean([Q[c][("cell",) + k][m][0] for k in cells]); gb = np.mean([Q[c][("cell",) + k][m][1] for k in cells], 0)
            mp = np.mean([Q[c][("bin", k[1])][m][0] for k in cells]); mb_ = np.mean([Q[c][("bin", k[1])][m][1] for k in cells], 0)
            xp = np.mean([Q[c][("binx", g, k[1])][m][0] for k in cells]); xb = np.mean([Q[c][("binx", g, k[1])][m][1] for k in cells], 0)
            nat = Q[c]["all"][m]
            row.update({m: 100 * gp, m + "_mix": 100 * mp, "d_" + m: 100 * (gp - mp),
                        "d_" + m + "_lo": 100 * ci(gb - mb_)[0], "d_" + m + "_hi": 100 * ci(gb - mb_)[1],
                        "d_" + m + "_sig": sig(gb - mb_),
                        m + "_mixx": 100 * xp, "dx_" + m: 100 * (gp - xp), "dx_" + m + "_sig": sig(gb - xb),
                        m + "_nat": 100 * nat[0], "dn_" + m: 100 * (gp - nat[0]), "dn_" + m + "_sig": sig(gb - nat[1])})
        if c not in API:
            row["lat_ms"] = float(np.mean([lat_cell(c, *k) for k in cells]))
            row["ktok_ms"] = float(np.exp(np.mean([np.log(per_ktok(c, k)) for k in cells])))
            row["ktok_ms_mix"] = float(np.exp(np.mean([np.log(mixed_per_ktok(c, k[1])) for k in cells])))
            row["time_ratio"] = row["ktok_ms"] / row["ktok_ms_mix"]
            row["time_ratio_x"] = row["ktok_ms"] / float(np.exp(np.mean([np.log(mixed_per_ktok(c, k[1], g)) for k in cells])))
        rows.append(row)
mixgap = pd.DataFrame(rows)
mixgap.to_csv(OUT / "mixed_gaps.csv", index=False)

srows = []
for g in GENRES:
    x = mixgap[mixgap.genre == g]
    if not len(x):
        continue
    row = {"genre": g, "bins": x.bins.iloc[0], "targets": int(x.targets.iloc[0]),
           "share_of_mixed": float(np.mean([CELL[k].sum() / (d.src_bin == k[1]).sum() for k in COMP if k[0] == g]))}
    for m in QM:
        xm = x[x["d_" + m].notna()]
        up = (xm["d_" + m] > 0) & xm["d_" + m + "_sig"]; dn = (xm["d_" + m] < 0) & xm["d_" + m + "_sig"]
        row[m + "_up"], row[m + "_down"], row[m + "_n"] = int(up.sum()), int(dn.sum()), len(xm)
    xl = x[x.time_ratio.notna()]
    row.update({"time_ratio_median": float(xl.time_ratio.median()), "time_ratio_min": float(xl.time_ratio.min()),
                "time_ratio_max": float(xl.time_ratio.max())})
    srows.append(row)
pd.DataFrame(srows).to_csv(OUT / "mixed_genre_summary.csv", index=False)
crow = []
for (g, b) in ELIG:
    crow.append({"genre": g, "bin": b, "n": int(CELL[(g, b)].sum()), "unsupported": int((y[CELL[(g, b)]] == 0).sum()),
                 "comparable": (g, b) in COMP, "bin_total": int((d.src_bin == b).sum())})
pd.DataFrame(crow).to_csv(OUT / "cells_design.csv", index=False)
print("v13 additions written", flush=True)

# ================================================================== v14 (2026-12-11) additions
# Length-matched comparison (user, 2026-12-11: report raw values, genre against the mixed benchmark):
# a genre's value and the mixed benchmark's value are both weighted over the genre's length bins by the genre's own
# number of targets in each bin, so the reference is the mixed benchmark with the genre's length distribution.
# Per genre: mean shift over verifiers, slope and intercept of genre value on mixed value across verifiers,
# Kendall tau between the two orderings and significant reversals, each with a bootstrap over sources.
from scipy.stats import kendalltau as _ktau

VER10 = [c for c, _ in VER]
W14 = {g: {k[1]: CELL[k].sum() for k in COMP if k[0] == g} for g in GENRES}
W14 = {g: {b: n / sum(w.values()) for b, n in w.items()} for g, w in W14.items() if w}


def lm(c, g, m):
    """(genre point, genre boot, mixed point, mixed boot) weighted by the genre's targets per bin"""
    w = W14[g]
    gp = sum(w[b] * Q[c][("cell", g, b)][m][0] for b in w); gb = sum(w[b] * Q[c][("cell", g, b)][m][1] for b in w)
    mp = sum(w[b] * Q[c][("bin", b)][m][0] for b in w); mb = sum(w[b] * Q[c][("bin", b)][m][1] for b in w)
    return gp, gb, mp, mb


def mixed_lat(c, b):
    """per-target latency over all genre cells in bin b, weighted by targets (ms)"""
    ks = [(g, b) for g in GENRES if NCELL.get((g, b)) and lat_cell(c, g, b) is not None]
    return sum(lat_cell(c, *k) * NCELL[k] for k in ks) / sum(NCELL[k] for k in ks)


def lm_time(c, g):
    """(genre ms/1K tok, mixed ms/1K tok, genre ms/target, mixed ms/target); geometric mean over bins, genre weights"""
    w = W14[g]
    gm = lambda f: float(np.exp(sum(w[b] * np.log(f(b)) for b in w)))
    return gm(lambda b: per_ktok(c, (g, b))), gm(lambda b: mixed_per_ktok(c, b)), \
        gm(lambda b: lat_cell(c, g, b)), gm(lambda b: mixed_lat(c, b))


rows, srows = [], []
for g in W14:
    for m in QM:
        cs = [c for c in VER10 if m in Q[c]["all"]]
        G_, Gb, M_, Mb = [], [], [], []
        for c in cs:
            gp, gb, mp, mb = lm(c, g, m)
            G_.append(gp); Gb.append(gb); M_.append(mp); Mb.append(mb)
            dd = gb - mb
            r = {"genre": g, "metric": m, "config": c, "verifier": NAME[c], "genre_value": 100 * gp, "mixed_value": 100 * mp,
                 "d": 100 * (gp - mp), "d_lo": 100 * ci(dd)[0], "d_hi": 100 * ci(dd)[1], "d_sig": sig(dd)}
            if m == "auroc" and c not in API:
                gt, mt, gl, ml = lm_time(c, g)
                r.update({"genre_ms_per_ktok": gt, "mixed_ms_per_ktok": mt, "time_ratio": gt / mt,
                          "genre_ms_per_target": gl, "mixed_ms_per_target": ml})
            rows.append(r)
        G_, M_ = 100 * np.array(G_), 100 * np.array(M_)
        Gb, Mb = 100 * np.stack(Gb, 1), 100 * np.stack(Mb, 1)  # B x n
        D_ = Gb - Mb
        xc = Mb - Mb.mean(1, keepdims=True); yc = Gb - Gb.mean(1, keepdims=True)
        sb_ = (xc * yc).sum(1) / (xc ** 2).sum(1)
        sp = float(np.polyfit(M_, G_, 1)[0]); ip = float(np.polyfit(M_, G_, 1)[1])
        tau_b = np.array([_ktau(Mb[i], Gb[i])[0] for i in range(Mb.shape[0])])
        # significant reversals: pair ordered i above j on the mixed benchmark, genre order i above j in <= 2.5% of resamples
        rev = 0; revpairs = []
        for i in range(len(cs)):
            for j in range(len(cs)):
                if M_[i] > M_[j] and (Gb[:, i] > Gb[:, j]).mean() <= 0.025:
                    rev += 1; revpairs.append(f"{NAME[cs[j]]}>{NAME[cs[i]]}")
        top = cs[int(np.argmax(G_))]; top_mix = cs[int(np.argmax(M_))]
        dsig = np.array([sig(D_[:, i]) for i in range(len(cs))]); dpt = G_ - M_
        srows.append({"genre": g, "metric": m, "bins": " ".join(W14[g]), "targets": int(sum(CELL[(g, b)].sum() for b in W14[g])),
                      "share_of_mixed": float(sum(W14[g][b] * CELL[(g, b)].sum() / (d.src_bin == b).sum() for b in W14[g])),
                      "mean_shift": float(dpt.mean()), "mean_shift_lo": ci(D_.mean(1))[0], "mean_shift_hi": ci(D_.mean(1))[1],
                      "mean_shift_sig": sig(D_.mean(1)),
                      "slope": sp, "slope_lo": ci(sb_)[0], "slope_hi": ci(sb_)[1], "intercept": ip,
                      "tau": float(_ktau(M_, G_)[0]), "tau_lo": ci(tau_b)[0], "tau_hi": ci(tau_b)[1],
                      "reversals": rev, "reversed_pairs": "; ".join(revpairs),
                      "n_down": int(((dpt < 0) & dsig).sum()), "n_up": int(((dpt > 0) & dsig).sum()), "n": len(cs),
                      "first_genre": NAME[top], "first_mixed": NAME[top_mix],
                      "first_genre_ms": None if top in API else lm_time(top, g)[2]})
v14 = pd.DataFrame(rows)
v14.to_csv(OUT / "lm_values.csv", index=False)
v14s = pd.DataFrame(srows)
v14s.to_csv(OUT / "lm_summary.csv", index=False)
print("v14 additions written", flush=True)

# ================================================================== v15 (2026-12-11) additions
# Natural distribution only (user, 2026-12-11: RQ1 ignores length; length is RQ2): each genre's value on all its
# targets against the verifier's value on the whole natural distribution (all genres, the genre included).
# Per genre: mean shift over verifiers, slope of genre value on overall value across verifiers, Kendall tau and
# significant reversals, each with the bootstrap over sources; first verifier in the genre with its latency.
rows, srows = [], []
for g in GENRES:
    for m in QM:
        cs = [c for c, _ in VER if m in R[c]["all"]]
        G_, Gb, M_, Mb = [], [], [], []
        for c in cs:
            gp, gb = R[c][f"g:{g}"][m], R[c][f"g:{g}"]["b_" + m]
            mp, mb_ = R[c]["all"][m], R[c]["all"]["b_" + m]
            G_.append(gp); Gb.append(gb); M_.append(mp); Mb.append(mb_)
            dd = gb - mb_
            r = {"genre": g, "metric": m, "config": c, "verifier": NAME[c], "genre_value": 100 * gp, "overall_value": 100 * mp,
                 "d": 100 * (gp - mp), "d_lo": 100 * ci(dd)[0], "d_hi": 100 * ci(dd)[1], "d_sig": sig(dd)}
            if m == "auroc" and c not in API:
                r.update({"genre_ms_per_target": R[c][f"g:{g}"]["lat"], "overall_ms_per_target": R[c]["all"]["lat"],
                          "time_ratio": R[c][f"g:{g}"]["lat"] / R[c]["all"]["lat"]})
            rows.append(r)
        G_, M_ = 100 * np.array(G_), 100 * np.array(M_)
        Gb, Mb = 100 * np.stack(Gb, 1), 100 * np.stack(Mb, 1)
        D_ = Gb - Mb
        xc = Mb - Mb.mean(1, keepdims=True); yc = Gb - Gb.mean(1, keepdims=True)
        sb_ = (xc * yc).sum(1) / (xc ** 2).sum(1)
        sp, ip = (float(v) for v in np.polyfit(M_, G_, 1))
        tau_b = np.array([kendalltau(Mb[i], Gb[i])[0] for i in range(Mb.shape[0])])
        rev = 0; revpairs = []
        for i in range(len(cs)):
            for j in range(len(cs)):
                if M_[i] > M_[j] and (Gb[:, i] > Gb[:, j]).mean() <= 0.025:
                    rev += 1; revpairs.append(f"{NAME[cs[j]]}>{NAME[cs[i]]}")
        dsig = np.array([sig(D_[:, i]) for i in range(len(cs))]); dpt = G_ - M_
        top = cs[int(np.argmax(G_))]
        srows.append({"genre": g, "metric": m, "targets": int(GM[g].sum()), "share_of_overall": float(GM[g].mean()),
                      "mean_shift": float(dpt.mean()), "mean_shift_lo": ci(D_.mean(1))[0], "mean_shift_hi": ci(D_.mean(1))[1],
                      "mean_shift_sig": sig(D_.mean(1)),
                      "slope": sp, "slope_lo": ci(sb_)[0], "slope_hi": ci(sb_)[1], "intercept": ip,
                      "tau": float(kendalltau(M_, G_)[0]), "tau_lo": ci(tau_b)[0], "tau_hi": ci(tau_b)[1],
                      "reversals": rev, "reversed_pairs": "; ".join(revpairs),
                      "n_down": int(((dpt < 0) & dsig).sum()), "n_up": int(((dpt > 0) & dsig).sum()), "n": len(cs),
                      "first_genre": NAME[top], "first_overall": NAME[cs[int(np.argmax(M_))]],
                      "first_genre_ms": None if top in API else R[top][f"g:{g}"]["lat"]})
pd.DataFrame(rows).to_csv(OUT / "nat_values.csv", index=False)
pd.DataFrame(srows).to_csv(OUT / "nat_summary.csv", index=False)
print("v15 additions written", flush=True)

# ================================================================== v16 (2026-12-11) additions
# Compute return on the natural distribution (user, 2026-12-11: efficiency = how quality changes when compute doubles,
# e.g. model parameters or time; no composite metric). For each ladder of one method, quality (x100) is regressed on
# log2 compute across its configurations, on all genres and on each genre (natural, no length control); the slope is
# the gain per doubling. A genre's return is compared with the all-genre return by the bootstrap over sources.
# Parameter axis: parameter counts as listed in the configuration table of the method doc. Time axis: latency per target in the same setting; a
# ladder whose latency span in a setting is under 1.5x gets no time slope there (no extra compute spent).
PARAMS = {"judge-qwen3.5-2b-aggrefact": 2e9, "judge-qwen3.5-4b-aggrefact": 4e9, "judge-qwen3.5-9b-aggrefact": 9e9,
          "alignscore-base": 164e6, "alignscore-large": 408e6,
          "minicheck-rbta": 355e6, "minicheck-dbta": 435e6, "minicheck-ft5": 783e6, "minicheck-bespoke7b": 7e9}
PLAD = {"Qwen3.5 (2B, 4B, 9B)": ["judge-qwen3.5-2b-aggrefact", "judge-qwen3.5-4b-aggrefact", "judge-qwen3.5-9b-aggrefact"],
        "AlignScore (base, large)": ["alignscore-base", "alignscore-large"],
        "MiniCheck (RoBERTa to 7B)": ["minicheck-rbta", "minicheck-dbta", "minicheck-ft5", "minicheck-bespoke7b"]}
TLAD = {**PLAD, "FactCC (whole, chunked)": ["factcc-official", "factcc-chunked"],
        "HHEM (1.0, 2.1)": ["hhem-1.0-open", "hhem-2.1-open"]}
ST16 = ["all"] + GENRES
for c in sorted({c for lad in TLAD.values() for c in lad} | set(LOC)):
    if True:
        s = d[c].values.astype(float)
        ok = ~np.isnan(s)
        pred = np.where(ok, (s >= 0.5).astype(float), np.nan) if info[c]["binary"] else oof_decisions(s, ok)
        for g in GENRES:
            Q[c][("gen", g)] = metrics_on(c, s, ok, pred, GM[g])
qv = lambda c, st, m: Q[c]["all"][m] if st == "all" else Q[c][("gen", st)][m]
lt = lambda c, st: latency(c) if st == "all" else latency(c, [st])


def slope_rows(kind, name, cs, xfun):
    out = []
    base = {}
    for st in ST16:
        x = xfun(cs, st)
        span = float(2 ** (x.max() - x.min()))
        for m in ["auroc", "bacc"]:
            qp = 100 * np.array([qv(c, st, m)[0] for c in cs]); qb = 100 * np.stack([qv(c, st, m)[1] for c in cs], 1)
            ok_ = kind == "params" or span >= 1.5
            sp = float(ols(x, qp)) if ok_ else np.nan
            sb = ols(x, qb) if ok_ else None
            r = {"axis": kind, "ladder": name, "setting": st, "metric": m, "span": span,
                 "slope": sp, "lo": ci(sb)[0] if ok_ else np.nan, "hi": ci(sb)[1] if ok_ else np.nan,
                 "quality_low": qp[0], "quality_high": qp[-1],
                 "latency_low_ms": lt(cs[0], st), "latency_high_ms": lt(cs[-1], st)}
            if st == "all":
                base[m] = (sp, sb)
            elif ok_ and base[m][1] is not None:
                db = sb - base[m][1]
                r.update({"d": sp - base[m][0], "d_lo": ci(db)[0], "d_hi": ci(db)[1], "d_sig": sig(db)})
            out.append(r)
    return out


rows16 = []
for name, cs in PLAD.items():
    rows16 += slope_rows("params", name, cs, lambda cs, st: np.log2(np.array([PARAMS[c] for c in cs])))
for name, cs in TLAD.items():
    rows16 += slope_rows("time", name, cs, lambda cs, st: np.log2(np.array([lt(c, st) for c in cs])))
rows16 += slope_rows("time", "Across methods (9 local)", LOC, lambda cs, st: np.log2(np.array([lt(c, st) for c in cs])))
pd.DataFrame(rows16).to_csv(OUT / "compute_return_natural.csv", index=False)
print("v16 additions written", flush=True)
vals16 = []
for c in sorted({c for lad in TLAD.values() for c in lad} | set(LOC)):
    for st in ST16:
        r = {"config": c, "verifier": NAMEALL[c], "setting": st, "params": PARAMS.get(c), "latency_ms": lt(c, st)}
        for m in QM:
            if m in Q[c]["all"]:
                r[m] = 100 * qv(c, st, m)[0]
        vals16.append(r)
pd.DataFrame(vals16).to_csv(OUT / "compute_return_values.csv", index=False)
print("v16 values written", flush=True)
# ================================================================== v17 (2026-12-11) additions
# Efficiency as the quality-latency Pareto frontier and the gap to it (user, 2026-12-11: "改用前沿+差距").
# In each setting (all genres; each genre, natural distribution) the 9 selected local verifiers are points
# (latency per target in that setting, quality x100). The frontier at latency t is the best quality reached by any
# verifier with latency <= t (non-decreasing step function, no interpolation). A verifier's gap is the frontier at its
# own latency minus its quality: 0 on the frontier, otherwise the points lost against a verifier at most as slow.
# Latency is the measured mean and is held fixed; quality is resampled with the paired source bootstrap, the frontier
# being rebuilt in every resample. A genre's gap is compared with the all-genre gap by the same bootstrap.
def front_gap(q, lat):
    """q: (k,) or (k,B) quality; lat: (k,) latency -> gap with the shape of q"""
    return np.stack([q[lat <= lat[i]].max(0) - q[i] for i in range(len(lat))])


rows17 = []
for m in ["auroc", "bacc"]:
    base = {}
    for st in ST16:
        lat = np.array([lt(c, st) for c in LOC])
        qp = 100 * np.array([qv(c, st, m)[0] for c in LOC]); qb = 100 * np.stack([qv(c, st, m)[1] for c in LOC])
        gp, gb = front_gap(qp, lat), front_gap(qb, lat)
        for i, c in enumerate(LOC):
            r = {"config": c, "verifier": NAMEALL[c], "setting": st, "metric": m, "latency_ms": lat[i],
                 "quality": qp[i], "gap": gp[i], "gap_lo": ci(gb[i])[0], "gap_hi": ci(gb[i])[1],
                 "on_frontier": bool(gp[i] <= 1e-9), "p_frontier": float(np.mean(gb[i] <= 1e-9))}
            if st == "all":
                base[c] = (gp[i], gb[i])
            else:
                db = gb[i] - base[c][1]
                r.update({"d": gp[i] - base[c][0], "d_lo": ci(db)[0], "d_hi": ci(db)[1], "d_sig": sig(db)})
            rows17.append(r)
pd.DataFrame(rows17).to_csv(OUT / "frontier_natural.csv", index=False)
print("v17 frontier written", flush=True)

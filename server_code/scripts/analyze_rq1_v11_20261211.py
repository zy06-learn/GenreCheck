"""v11 (2026-12-11): AUROC and BAcc are both main quality metrics (user, 2026-12-11); FNR/FPR stay as the error-direction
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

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



# ================================================================== RQ2 natural-data analyses (2026-12-13)
# Appended to lines 1-183 of the final RQ1 analysis (same targets, same verifiers, same bootstrap draws and OOF
# thresholds), so every number here is paired with RQ1. Usage (project root):
#   python -u scripts/analyze_rq2_natural_20261213.py results/rq1_natural_20261203 results/rq2_natural_20261213b
# Outputs: common_set.json, profiles.csv, effects.csv, effects_contrast.csv, decomposition.csv
# Common set: analysis-set targets with at least one located unit (all dimensions defined). Dimension strata:
#   L1 evidence density: tertiles of L1 within each source length bin (low = sparsest)
#   L2 evidence span: 0 (one place) / low / high, split at the median of the targets with more than one place
#   I1 lexical coverage (against the source set): tertiles over the common set
#   I2 target side: needs context or not; I2 source side: share of source-set units needing context 0 / (0,1) / 1
#   I3 numbers: none / copied / derived (some figure not in the source set)
# Decomposition: Oaxaca-Blinder (twofold, the mixed benchmark as reference), per class on the OOF decisions, so the
# BAcc gap = (TPR gap + TNR gap) / 2 is split exactly; categorical coefficients normalized (Yun 2005) so the
# detailed coefficient part does not depend on the omitted category. The mixed benchmark is reweighted per class to
# the genre's length distribution, so length contributes nothing to the composition part.
ROOT = TAB.parent.parent
dm = pd.read_csv(ROOT / "results/rq2_dimensions_20261204/dimensions.csv")
i2 = pd.read_csv(ROOT / "results/rq2_i2_context_v2_full_20261209/i2_context.csv")
i3 = pd.read_csv(ROOT / "results/rq2_i3_numbers_v3_20261209/i3_numbers.csv")
X = d[["id"]].merge(dm[["id", "L1a_share", "L2b_span_ratio", "I1_cov_src"]], on="id", how="left") \
    .merge(i2[["id", "I2_tgt", "I2_src_share"]], on="id", how="left").merge(i3[["id", "I3_src"]], on="id", how="left")
assert len(X) == len(d) and (X.id.values == d.id.values).all()
COMMON = X.L1a_share.notna().values
BIN = d.src_bin.values
VER10 = [c for c, _ in VER]
NAME = dict(VER)

# ---------------------------------------------------------------- strata
ST = {}
l1 = X.L1a_share.values
s = np.full(len(d), None, object)
for b in BINS:
    m = COMMON & (BIN == b)
    if m.sum():
        q1, q2 = np.quantile(l1[m], [1 / 3, 2 / 3])
        s[m] = np.where(l1[m] <= q1, "low", np.where(l1[m] <= q2, "mid", "high"))
ST["L1"] = s
l2 = X.L2b_span_ratio.values
med2 = float(np.median(l2[COMMON & (l2 > 0)]))
ST["L2"] = np.where(~COMMON, None, np.where(l2 == 0, "zero", np.where(l2 <= med2, "low", "high"))).astype(object)
i1 = X.I1_cov_src.values
c1, c2 = np.quantile(i1[COMMON], [1 / 3, 2 / 3])
ST["I1"] = np.where(~COMMON, None, np.where(i1 <= c1, "low", np.where(i1 <= c2, "mid", "high"))).astype(object)
it = X.I2_tgt.values
ST["I2t"] = np.where(~COMMON | np.isnan(it), None, np.where(it == 1, "yes", "no")).astype(object)
isr = X.I2_src_share.values
ST["I2s"] = np.where(~COMMON | np.isnan(isr), None, np.where(isr == 0, "none", np.where(isr < 1, "some", "all"))).astype(object)
i3v = X.I3_src.map({"none": "none", "copied": "copied", "not_in_set": "derived"}).values
ST["I3"] = np.where(~COMMON | pd.isna(i3v), None, i3v).astype(object)
LEVELS = {"L1": ["high", "mid", "low"], "L2": ["zero", "low", "high"], "I1": ["high", "mid", "low"],
          "I2t": ["no", "yes"], "I2s": ["none", "some", "all"], "I3": ["none", "copied", "derived"]}
EASY_HARD = {"L1": ("high", "low"), "L2": ("zero", "high"), "I1": ("high", "low"), "I2t": ("no", "yes"),
             "I2s": ("none", "all"), "I3": ("copied", "derived")}
DIMS = list(LEVELS)
cs = {"common": int(COMMON.sum()), "common_unsupported": int((COMMON & (y == 0)).sum()),
      "outside": int((~COMMON).sum()), "outside_unsupported": int((~COMMON & (y == 0)).sum()),
      "L2_median_multi": med2, "I1_cuts": [float(c1), float(c2)],
      "defined": {k: int(pd.notna(v[COMMON]).sum()) for k, v in ST.items()},
      "levels": {k: {lv: int((v == lv).sum()) for lv in LEVELS[k]} for k, v in ST.items()},
      "L1_cuts": {b: [float(x) for x in np.quantile(l1[COMMON & (BIN == b)], [1 / 3, 2 / 3])] for b in BINS}}
(OUT / "common_set.json").write_text(json.dumps(cs, indent=1))
print("common set", cs["common"], flush=True)

# ---------------------------------------------------------------- decisions (same OOF rule as RQ1)
SC, PRED = {}, {}
for c in VER10:
    sv = d[c].values.astype(float)
    ok = ~np.isnan(sv)
    SC[c] = sv
    PRED[c] = np.where(ok, (sv >= 0.5).astype(float), np.nan) if info[c]["binary"] else oof_decisions(sv, ok)


def mets(c, m):
    tpr, tnr, tpr_b, tnr_b = rates(PRED[c], m)
    out = {"tpr": (tpr, tpr_b), "tnr": (tnr, tnr_b), "bacc": ((tpr + tnr) / 2, (tpr_b + tnr_b) / 2)}
    out["auroc"] = auroc(SC[c], m) if not info[c]["binary"] else (np.nan, np.full(B, np.nan))
    return out


def eligible(m):
    return m.sum() >= MIN_CELL and (y[m] == 1).sum() >= MIN_CLASS and (y[m] == 0).sum() >= MIN_CLASS


W14 = {g: {k[1]: CELL[k].sum() for k in COMP if k[0] == g} for g in GENRES}
W14 = {g: {b: n / sum(w.values()) for b, n in w.items()} for g, w in W14.items() if w}

# ---------------------------------------------------------------- genre profiles at equal length
VARS = {"L1 density": (l1, COMMON), "L2 multi-place share": ((l2 > 0).astype(float), COMMON),
        "L2 span": (l2, COMMON), "I1 coverage": (i1, COMMON),
        "I1 coverage | supported": (i1, COMMON & (y == 1)), "I1 coverage | unsupported": (i1, COMMON & (y == 0)),
        "I2 target needs context": (it, COMMON & ~np.isnan(it)), "I2 source share": (isr, COMMON & ~np.isnan(isr)),
        "I3 has numbers": ((ST["I3"] != "none").astype(float), COMMON & pd.notna(ST["I3"])),
        "I3 derived": ((ST["I3"] == "derived").astype(float), COMMON & pd.notna(ST["I3"])),
        "I3 derived | supported": ((ST["I3"] == "derived").astype(float), COMMON & pd.notna(ST["I3"]) & (y == 1)),
        "I3 derived | unsupported": ((ST["I3"] == "derived").astype(float), COMMON & pd.notna(ST["I3"]) & (y == 0)),
        "unsupported share": ((y == 0).astype(float), COMMON)}


def wmean(v, m):
    return float(v[m].mean()), (W[:, m] @ v[m]) / W[:, m].sum(1)


rows = []
for g in W14:
    for name, (v, base) in VARS.items():
        gp, gb, mp, mb, n = 0.0, 0.0, 0.0, 0.0, 0
        wsum = 0.0
        for b, w in W14[g].items():
            mg, mm = base & GM[g] & (BIN == b), base & (BIN == b)
            if mg.sum() == 0:
                continue
            a, ab = wmean(v, mg); r, rb = wmean(v, mm)
            gp += w * a; gb = gb + w * ab; mp += w * r; mb = mb + w * rb; wsum += w; n += int(mg.sum())
        gp, gb, mp, mb = gp / wsum, gb / wsum, mp / wsum, mb / wsum
        dd = gb - mb
        rows.append({"genre": g, "dim": name, "genre_value": gp, "mixed_value": mp, "d": gp - mp, "d_lo": ci(dd)[0],
                     "d_hi": ci(dd)[1], "d_sig": sig(dd), "n": n, "natural_genre_value": float(v[base & GM[g]].mean())})
pd.DataFrame(rows).to_csv(OUT / "profiles.csv", index=False)
print("profiles written", flush=True)

# ---------------------------------------------------------------- dimension effects within length bins
def blat(c, b):
    return None if c in API else latency(c, None, [b])


erows, crows = [], []
for D in DIMS:
    lv = LEVELS[D]
    bins = [b for b in BINS if all(eligible(COMMON & (BIN == b) & (ST[D] == x)) for x in lv)]
    wb = {b: int((COMMON & (BIN == b) & pd.notna(ST[D])).sum()) for b in bins}
    tot = sum(wb.values())
    wb = {b: n / tot for b, n in wb.items()}
    for c in VER10:
        vals = {}
        for x in lv:
            acc = {}
            for b in bins:
                mm = mets(c, COMMON & (BIN == b) & (ST[D] == x))
                for k, (p, bb) in mm.items():
                    pp, qq = acc.get(k, (0.0, 0.0))
                    acc[k] = (pp + wb[b] * p, qq + wb[b] * bb)
            vals[x] = acc
            lat = None if c in API else float(np.exp(sum(wb[b] * np.log(blat(c, b)) for b in bins)))
            erows.append({"dim": D, "stratum": x, "config": c, "verifier": NAME[c], "bins": " ".join(bins),
                          "n": int((COMMON & np.isin(BIN, bins) & (ST[D] == x)).sum()), "latency_ms": lat,
                          **{k: 100 * acc[k][0] for k in ["auroc", "bacc", "tpr", "tnr"]},
                          "fnr": 100 * (1 - acc["tpr"][0]), "fpr": 100 * (1 - acc["tnr"][0])})
        e, h = EASY_HARD[D]
        for k in ["auroc", "bacc", "tpr", "tnr"]:
            dd = 100 * (vals[h][k][1] - vals[e][k][1])
            crows.append({"dim": D, "easy": e, "hard": h, "config": c, "verifier": NAME[c], "metric": k,
                          "easy_value": 100 * vals[e][k][0], "hard_value": 100 * vals[h][k][0],
                          "d": 100 * (vals[h][k][0] - vals[e][k][0]), "d_lo": ci(dd)[0], "d_hi": ci(dd)[1],
                          "d_sig": sig(dd) if not np.isnan(dd).all() else False})
    print("effects", D, bins, flush=True)
pd.DataFrame(erows).to_csv(OUT / "effects.csv", index=False)
pd.DataFrame(crows).to_csv(OUT / "effects_contrast.csv", index=False)

# ---------------------------------------------------------------- Oaxaca-Blinder decomposition of the genre gaps
DEC = COMMON & pd.notna(ST["I2t"]) & pd.notna(ST["I3"])
cols, groups = ["const"], {}
for D in DIMS:
    groups[D] = []
    for x in LEVELS[D][1:]:
        cols.append(f"{D}:{x}"); groups[D].append(len(cols) - 1)
groups["bins"] = []
for b in BINS[1:]:
    cols.append(f"bin:{b}"); groups["bins"].append(len(cols) - 1)
XM = np.zeros((len(d), len(cols)), np.float64)
XM[:, 0] = 1
for D in DIMS:
    for x, j in zip(LEVELS[D][1:], groups[D]):
        XM[:, j] = ST[D] == x
for b, j in zip(BINS[1:], groups["bins"]):
    XM[:, j] = BIN == b
k = len(cols)
ZZ = (XM[:, :, None] * XM[:, None, :]).reshape(len(d), k * k)


def fit(m, r):
    """weighted OLS of each verifier's correctness on X in mask m with fixed weights r: point + bootstrap betas"""
    Wm = W[:, m].astype(np.float64) * r[None, :]
    G = np.concatenate([(r @ ZZ[m])[None], Wm @ ZZ[m]]).reshape(-1, k, k)  # (1+B) x k x k
    Gi = np.linalg.pinv(G.astype(np.float64))
    xbar = np.concatenate([(r @ XM[m])[None], Wm @ XM[m]]) / np.concatenate([[r.sum()], Wm.sum(1)])[:, None]
    return Wm, Gi, xbar


def norm(beta):
    """Yun normalization: each categorical block (with its omitted level at 0) centred; constant absorbs the means"""
    beta = beta.copy()
    for D in DIMS + ["bins"]:
        j = groups[D]
        mu = beta[:, j].sum(1) / (len(j) + 1)
        beta[:, j] -= mu[:, None]
        beta[:, 0] += mu
        beta = np.concatenate([beta, -mu[:, None]], 1)  # omitted level, appended at the end in DIMS+bins order
    return beta


def xfull(xbar):
    om = [1 - xbar[:, groups[D]].sum(1) for D in DIMS + ["bins"]]
    return np.concatenate([xbar, np.stack(om, 1)], 1)


blocks = {D: groups[D] + [k + i] for i, D in enumerate(DIMS + ["bins"])}
drows = []
for g in W14:
    bins = list(W14[g])
    for cls, mname in [(1, "tpr"), (0, "tnr")]:
        cache = {}
        for c in VER10:
            sc = ~np.isnan(PRED[c])
            mA = DEC & sc & GM[g] & np.isin(BIN, bins) & (y == cls)
            mB = DEC & sc & np.isin(BIN, bins) & (y == cls)
            nA = {b: (mA & (BIN == b)).sum() for b in bins}
            nB = {b: (mB & (BIN == b)).sum() for b in bins}
            rB = np.array([nA[b] / nB[b] for b in BIN[mB]], np.float64)
            rA = np.ones(mA.sum(), np.float64)
            key = (mA.tobytes(), mB.tobytes())
            if key not in cache:
                cache = {key: (fit(mA, rA), fit(mB, rB))}
            (WA, GiA, xA), (WB, GiB, xB) = cache[key]
            corr = (PRED[c] == y).astype(np.float64)
            bA = np.einsum("bij,bj->bi", GiA, np.concatenate([(rA @ (XM[mA] * corr[mA, None]))[None], WA @ (XM[mA] * corr[mA, None])]))
            bB = np.einsum("bij,bj->bi", GiB, np.concatenate([(rB @ (XM[mB] * corr[mB, None]))[None], WB @ (XM[mB] * corr[mB, None])]))
            nbA, nbB, fxA, fxB = norm(bA), norm(bB), xfull(xA), xfull(xB)
            yA = (fxA * nbA).sum(1); yB = (fxB * nbB).sum(1)
            parts = {"gap": yA - yB}
            for D in DIMS:
                j = blocks[D]
                parts[f"comp:{D}"] = ((fxA[:, j] - fxB[:, j]) * nbB[:, j]).sum(1)
                parts[f"coef:{D}"] = (fxA[:, j] * (nbA[:, j] - nbB[:, j])).sum(1)
            j = blocks["bins"]
            parts["remainder"] = nbA[:, 0] - nbB[:, 0] + (fxA[:, j] * (nbA[:, j] - nbB[:, j])).sum(1) \
                + ((fxA[:, j] - fxB[:, j]) * nbB[:, j]).sum(1)
            parts["comp:total"] = sum(parts[f"comp:{D}"] for D in DIMS)
            parts["coef:total"] = sum(parts[f"coef:{D}"] for D in DIMS)
            chk = parts["comp:total"] + parts["coef:total"] + parts["remainder"] - parts["gap"]
            assert np.abs(chk).max() < 1e-9, chk
            for p, v in parts.items():
                drows.append({"genre": g, "config": c, "verifier": NAME[c], "metric": mname, "part": p,
                              "value": 100 * v[0], "boot": 100 * v[1:], "nA": int(mA.sum()), "nB": int(mB.sum())})
    print("decomposition", g, flush=True)
dec = pd.DataFrame(drows)
# BAcc = (TPR + TNR) / 2, part by part
bac = dec[dec.metric == "tpr"].merge(dec[dec.metric == "tnr"], on=["genre", "config", "verifier", "part"])
bac = pd.DataFrame({"genre": bac.genre, "config": bac.config, "verifier": bac.verifier, "metric": "bacc",
                    "part": bac.part, "value": (bac.value_x + bac.value_y) / 2,
                    "boot": [(a + b) / 2 for a, b in zip(bac.boot_x, bac.boot_y)], "nA": bac.nA_x + bac.nA_y,
                    "nB": bac.nB_x + bac.nB_y})
dec = pd.concat([dec, bac], ignore_index=True)
dec["lo"] = [ci(b)[0] for b in dec.boot]
dec["hi"] = [ci(b)[1] for b in dec.boot]
dec["sig"] = [sig(b) for b in dec.boot]
dec.drop(columns="boot").to_csv(OUT / "decomposition.csv", index=False)
print("done ->", OUT, flush=True)

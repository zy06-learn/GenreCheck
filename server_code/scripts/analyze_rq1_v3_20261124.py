"""RQ1 on the natural distribution: overall performance and genre gaps (methods, Section 2).

Main metric BAcc (positive class = supported); false-alarm rate = 1 - TPR, miss rate = 1 - TNR; AUROC auxiliary;
latency L = batch wall time / attempted targets; efficiency score E = z(BAcc) - z(log10 L), where z uses the mean
and SD (ddof=0) over the local (non-API) verifiers on the whole analysis set; the same constants are used in every
genre. Genre efficiency gap dE = E_g - E = quality part dz(BAcc) + speed part -dz(log10 L). Intervals of E and dE
resample BAcc only (latency and the constants are fixed).
Thresholds: pooled and genre thresholds, each fitted by five-fold cross-validation over source clusters
(out-of-fold decisions). Gap: Delta_{v,g} = BAcc_{v,g} - BAcc_v at the pooled threshold. Intervals: 1,000
bootstrap resamples of source clusters, shared by every statistic (paired). Binary verifiers use score >= 0.5.

Usage: python3 scripts/analyze_rq1_v3_20261124.py TABLE_DIR OUT_DIR
Outputs: numbers.json, tab_overall.tex, tab_gaps.tex, tab_errors.tex, tab_eff.tex
(v3 of analyze_rq1_v2_20261124.py: the cost-per-informed-decision metric is replaced by E; all else unchanged.)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

TAB, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GSHORT = ["News", "Papers", "Reports", "Web", "Meet.", "Interv.", "Dial.", "Narr."]
NAMES = [("summac-zs-vitc-fullread", "SummaC-ZS"), ("summac-conv-vitc", "SummaC-Conv"), ("infuse", "InFusE"),
         ("alignscore-base", "AlignScore-base"), ("alignscore-large", "AlignScore-large"),
         ("minicheck-rbta", "MiniCheck-RoBERTa"), ("minicheck-dbta", "MiniCheck-DeBERTa"),
         ("minicheck-ft5", "MiniCheck-FT5"), ("minicheck-bespoke7b", "Bespoke-MiniCheck-7B"),
         ("factcg-official", "FactCG"), ("factcc-official", "FactCC"), ("factcc-chunked", "FactCC, chunked"),
         ("hhem-2.1-open", "HHEM-2.1-Open"), ("hhem-1.0-open", "HHEM-1.0-Open"), ("lex-rougeL-p", "ROUGE-L"),
         ("judge-qwen3.5-0.8b-aggrefact", "Qwen3.5-0.8B"), ("judge-qwen3.5-2b-aggrefact", "Qwen3.5-2B"),
         ("judge-qwen3.5-4b-aggrefact", "Qwen3.5-4B"), ("judge-qwen3.5-9b-aggrefact", "Qwen3.5-9B"),
         ("judge-qwen3.5-27b-aggrefact", "Qwen3.5-27B"), ("judge-qwen3.8-27b-aggrefact", "Qwen3.8-27B"),
         ("judge-claude-sonnet-5.5-whole", "Claude Sonnet 5.5")]
API = {"judge-claude-sonnet-5.5-whole"}
B, K, SEED = 1000, 5, 20261124
rng = np.random.default_rng(SEED)

info = json.loads((TAB / "verifiers.json").read_text())
VER = [(c, n) for c, n in NAMES if c in info]
d = pd.read_csv(TAB / "targets.csv")
d = d[d.noncheckable == 0].reset_index(drop=True)
y = d.faithful.values.astype(int)
cl = d.source_cluster_id.astype("category").cat.codes.values
ncl = cl.max() + 1
fold = rng.permutation(np.arange(ncl) % K)[cl]
G = {g: (d.genre == g).values for g in GENRES}
draw = np.stack([np.bincount(rng.integers(0, ncl, ncl), minlength=ncl) for _ in range(B)])
W = draw[:, cl].astype(np.float32)  # B x n, paired across all statistics


def best_threshold(s, yy):
    o = np.argsort(-s, kind="mergesort")
    s_, y_ = s[o], yy[o]
    tp, fp = np.cumsum(y_), np.cumsum(1 - y_)
    P, N = y_.sum(), len(y_) - y_.sum()
    last = np.append(s_[1:] != s_[:-1], True)
    ba = 0.5 * (tp / max(P, 1) + (N - fp) / max(N, 1))
    ba[~last] = -1
    return float(s_[int(np.argmax(ba))])


def oof_decisions(s, ok, groups):
    """Out-of-fold decisions (1 = supported) with a threshold fitted on the other folds of the same group."""
    pred = np.full(len(s), np.nan)
    for gm in groups:
        for k in range(K):
            fit = gm & ok & (fold != k)
            app = gm & ok & (fold == k)
            if app.any():
                pred[app] = s[app] >= best_threshold(s[fit], y[fit])
    return pred


def rates(pred, mask, w=None):
    """(TPR, TNR) on scored targets in mask; w = bootstrap weights (B x n) or None."""
    m = mask & ~np.isnan(pred)
    p, yy = pred[m] == 1, y[m]
    if w is None:
        return float(p[yy == 1].mean()), float((~p[yy == 0]).mean())
    ww = w[:, m]
    tpr = ww[:, (yy == 1) & p].sum(1) / ww[:, yy == 1].sum(1)
    tnr = ww[:, (yy == 0) & ~p].sum(1) / ww[:, yy == 0].sum(1)
    return tpr, tnr


def auroc(s, yy):
    from scipy.stats import rankdata
    r = rankdata(s)
    P, N = yy.sum(), len(yy) - yy.sum()
    return float((r[yy == 1].sum() - P * (P + 1) / 2) / (P * N))


ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

# latency per target (ms): all batches, and per genre
cost = pd.read_csv(TAB / "batches.csv")
cost["genre"] = cost.level.str.split("|").str[0]
lat = {}
for c, _ in VER:
    cc = cost[cost.config == c]
    lat[c] = {"all": 1000 * cc.elapsed_s.sum() / cc.attempted.sum(),
              **{g: 1000 * x.elapsed_s.sum() / x.attempted.sum() for g, x in cc.groupby("genre")}}

num = {"analysis_targets": int(len(d)), "unsupported": int((y == 0).sum()), "verifiers": {}}
ALL = np.ones(len(d), bool)
boot = {}  # c -> (overall BAcc resamples, genre delta resamples), for the efficiency score
for c, name in VER:
    s = d[c].values.astype(float)
    ok = ~np.isnan(s)
    binary = info[c]["binary"]
    if binary:
        pool = np.where(ok, (s >= 0.5).astype(float), np.nan)
        gen = pool.copy()
    else:
        pool = oof_decisions(s, ok, [ALL])
        gen = oof_decisions(s, ok, [G[g] for g in GENRES])
    tpr_b, tnr_b = rates(pool, ALL, W)
    tpr, tnr = rates(pool, ALL)
    ba_all_b = (tpr_b + tnr_b) / 2
    v = {"name": name, "binary": binary, "api": c in API, "coverage": float(ok.mean()),
         "bacc": (tpr + tnr) / 2, "bacc_ci": ci(ba_all_b), "far": 1 - tpr, "mr": 1 - tnr,
         "far_ci": ci(1 - tpr_b), "mr_ci": ci(1 - tnr_b),
         "auroc": None if binary else auroc(s[ok], y[ok]), "latency_ms": lat[c]["all"]}
    yy_fail = np.where(ok, pool, 1 - y)  # failures counted as wrong decisions
    v["bacc_fail_wrong"] = float(0.5 * ((yy_fail[y == 1] == 1).mean() + (yy_fail[y == 0] == 0).mean()))
    v["genres"] = {}
    deltas_b = []
    for g in GENRES:
        gt_b, gn_b = rates(pool, G[g], W)
        gt, gn = rates(pool, G[g])
        dt, dn = rates(gen, G[g])
        delta_b = (gt_b + gn_b) / 2 - ba_all_b
        deltas_b.append(delta_b)
        v["genres"][g] = {
            "coverage": float(ok[G[g]].mean()), "bacc": (gt + gn) / 2, "delta": (gt + gn) / 2 - v["bacc"],
            "delta_ci": ci(delta_b), "delta_sig": bool(np.percentile(delta_b, 2.5) > 0 or np.percentile(delta_b, 97.5) < 0),
            "far": 1 - gt, "mr": 1 - gn, "d_far": (1 - gt) - v["far"], "d_mr": (1 - gn) - v["mr"],
            "bacc_genre_t": (dt + dn) / 2, "recovered": (dt + dn) / 2 - (gt + gn) / 2,
            "auroc": None if binary else auroc(s[G[g] & ok], y[G[g] & ok]),
            "latency_ms": lat[c].get(g)}
    D = np.stack(deltas_b, 1)  # B x 8
    boot[c] = (ba_all_b, D)
    dv = np.array([v["genres"][g]["delta"] for g in GENRES])
    v["range"], v["range_ci"] = float(dv.max() - dv.min()), ci(D.max(1) - D.min(1))
    v["worst"], v["worst_genre"] = float(dv.min()), GENRES[int(dv.argmin())]
    v["sd"], v["sd_ci"] = float(dv.std(ddof=1)), ci(D.std(1, ddof=1))
    num["verifiers"][c] = v
    print(name, f"BAcc {v['bacc']:.3f} range {v['range']:.3f} worst {v['worst']:+.3f} ({v['worst_genre']})", flush=True)

# ------------------------------------------------------------------ efficiency score E
LOC = [c for c, _ in VER if c not in API]
bacc_loc = np.array([num["verifiers"][c]["bacc"] for c in LOC])
logl_loc = np.log10([num["verifiers"][c]["latency_ms"] for c in LOC])
mb, sb, ml, sl = bacc_loc.mean(), bacc_loc.std(), logl_loc.mean(), logl_loc.std()
num["efficiency_constants"] = {"bacc_mean": mb, "bacc_sd": sb, "log10_latency_mean": ml, "log10_latency_sd": sl,
                               "verifiers": len(LOC)}
zq = lambda b: (b - mb) / sb
zt = lambda L: (np.log10(L) - ml) / sl
for c in LOC:
    v = num["verifiers"][c]
    ba_b, D = boot[c]
    v["E"] = float(zq(v["bacc"]) - zt(v["latency_ms"]))
    v["E_ci"] = ci(zq(ba_b) - zt(v["latency_ms"]))
    for i, g in enumerate(GENRES):
        x = v["genres"][g]
        q = x["delta"] / sb
        t = -(zt(x["latency_ms"]) - zt(v["latency_ms"]))
        dE_b = D[:, i] / sb + t
        x.update({"E": float(v["E"] + q + t), "dE": float(q + t), "dE_quality": float(q), "dE_speed": float(t),
                  "dE_ci": ci(dE_b), "dE_sig": bool(np.percentile(dE_b, 2.5) > 0 or np.percentile(dE_b, 97.5) < 0)})
print(f"E constants: BAcc {mb:.4f}/{sb:.4f}, log10 L {ml:.4f}/{sl:.4f}, n={len(LOC)}", flush=True)

(OUT / "numbers.json").write_text(json.dumps(num, indent=1, default=float))

# ------------------------------------------------------------------ LaTeX tables
f3 = lambda x: "--" if x is None else f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else f"$-${abs(x):.3f}".replace("0.", ".", 1)
pct = lambda x: f"{100 * x:.1f}"
e2 = lambda x: f"+{x:.2f}" if x >= 0 else f"$-${abs(x):.2f}"
sgn = lambda x: (f"+{100 * x:.1f}" if x >= 0 else f"$-${100 * abs(x):.1f}")
V = num["verifiers"]

lines = [r"\begin{tabular}{@{}l c c r r r r@{}}", r"\toprule",
         r"\textbf{Verifier} & \textbf{BAcc} & \textbf{AUROC} & \textbf{False alarm (\%)} & \textbf{Miss (\%)} & "
         r"\textbf{Latency (ms)} & \textbf{$E$} \\", r"\midrule"]
for c, _ in VER:
    v = V[c]
    lat_s = "--" if v["api"] else f"{v['latency_ms']:,.0f}"
    e_s = "--" if "E" not in v else f"{e2(v['E'])}\\,{{\\scriptsize[{e2(v['E_ci'][0])}, {e2(v['E_ci'][1])}]}}"
    lines.append(f"{v['name']} & {f3(v['bacc'])}\\,{{\\scriptsize[{f3(v['bacc_ci'][0])}, {f3(v['bacc_ci'][1])}]}} & "
                 f"{f3(v['auroc'])} & {pct(v['far'])} & {pct(v['mr'])} & {lat_s} & {e_s} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_overall.tex").write_text("\n".join(lines))

lines = [r"\begin{tabular}{@{}l " + "r " * 8 + "r l r@{}}", r"\toprule",
         r"\textbf{Verifier} & " + " & ".join(rf"\textbf{{{g}}}" for g in GSHORT) +
         r" & \textbf{Range} & \textbf{Worst} & \textbf{SD} \\", r"\midrule"]
for c, _ in VER:
    v = V[c]
    cells = []
    for g in GENRES:
        x = v["genres"][g]
        t = sgn(x["delta"])
        cells.append(rf"\textbf{{{t}}}" if x["delta_sig"] else t)
    lines.append(f"{v['name']} & " + " & ".join(cells) +
                 f" & {100 * v['range']:.1f} & {GSHORT[GENRES.index(v['worst_genre'])]} & {100 * v['sd']:.1f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_gaps.tex").write_text("\n".join(lines))

lines = [r"\begin{tabular}{@{}l " + "c " * 8 + "@{}}", r"\toprule",
         r"\textbf{Verifier} & " + " & ".join(rf"\textbf{{{g}}}" for g in GSHORT) + r" \\", r"\midrule"]
for c, _ in VER:
    v = V[c]
    lines.append(f"{v['name']} & " + " & ".join(f"{sgn(v['genres'][g]['d_far'])} / {sgn(v['genres'][g]['d_mr'])}"
                                                 for g in GENRES) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_errors.tex").write_text("\n".join(lines))

lines = [r"\begin{tabular}{@{}l r " + "r " * 8 + "@{}}", r"\toprule",
         r"\textbf{Verifier} & \textbf{$E$} & " + " & ".join(rf"\textbf{{{g}}}" for g in GSHORT) + r" \\", r"\midrule"]
for c, _ in VER:
    v = V[c]
    if "E" not in v:
        continue
    cells = [rf"\textbf{{{e2(v['genres'][g]['dE'])}}}" if v["genres"][g]["dE_sig"] else e2(v["genres"][g]["dE"]) for g in GENRES]
    lines.append(f"{v['name']} & {e2(v['E'])} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_eff.tex").write_text("\n".join(lines))
print("done ->", OUT)

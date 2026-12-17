"""RQ1 on natural data, round-1 verifiers: does verifier efficiency transfer across genres?

Input: targets.csv and batches.csv from scripts/export_rq1_natural_tables_20261123.py.
Output (OUT_DIR): numbers.json and LaTeX tables tab_*.tex. Figures: scripts/plot_rq1_natural_20261123.py.

Conventions
  * Analysis set: all targets except the non-checkable list of the tracing layer (never deleted, only filtered).
  * Positive class = supported. Scores are "higher = more supported" for every round-1 verifier.
  * Pooled threshold: the threshold that maximizes balanced accuracy on the whole analysis set (the leaderboard case).
    Genre threshold: the one that maximizes it within the genre (an optimistic, in-sample upper reference).
  * Missing scores (HHEM-2.1 CUDA OOM on long sources) are failures: quality is reported on scored targets together
    with coverage, and balanced accuracy is also given with failures counted as wrong.
  * 95% intervals: bootstrap over source clusters (targets sharing a source are resampled together).

Usage: python3 scripts/analyze_rq1_natural_20261123.py TABLE_DIR OUT_DIR
"""
import itertools, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

TAB, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
GLABEL = {g: g.capitalize() for g in GENRES}
VER = {"summac-zs-vitc-fullread": "SummaC-ZS", "alignscore-large": "AlignScore-L", "minicheck-ft5": "MiniCheck-FT5",
       "factcg-official": "FactCG", "hhem-2.1-open": "HHEM-2.1", "infuse": "InFusE"}
BINS = ["<=512", "512-1K", "1-2K", "2-4K", "4-8K", ">8K"]
B, SEED = 1000, 20261123
MIN_CELL, MIN_NEG = 100, 20
rng = np.random.default_rng(SEED)
num = {}

d = pd.read_csv(TAB / "targets.csv")
cost = pd.read_csv(TAB / "batches.csv")
num["all_targets"] = len(d)
d = d[d.noncheckable == 0].copy()
num["analysis_targets"] = len(d)
d["y"] = d.faithful.astype(int)
d["cl"] = d.source_cluster_id.astype("category").cat.codes
ncl = d.cl.max() + 1


# ---------------------------------------------------------------- metric helpers
def auroc(s, y, w=None):
    """Weighted AUROC with ties counted half (Mann-Whitney)."""
    w = np.ones_like(s) if w is None else w
    o = np.argsort(s, kind="mergesort")
    s, y, w = s[o], y[o], w[o]
    _, start = np.unique(s, return_index=True)
    grp = np.repeat(np.arange(len(start)), np.diff(np.append(start, len(s))))
    pos = np.bincount(grp, w * y)
    neg = np.bincount(grp, w * (1 - y))
    neg_below = np.cumsum(neg) - neg
    P, N = pos.sum(), neg.sum()
    return np.nan if P == 0 or N == 0 else float((pos * (neg_below + 0.5 * neg)).sum() / (P * N))


def rates(s, y, t, w=None):
    w = np.ones_like(s) if w is None else w
    p = s >= t
    tpr = (w * (p & (y == 1))).sum() / (w * (y == 1)).sum()
    tnr = (w * (~p & (y == 0))).sum() / (w * (y == 0)).sum()
    return float(tpr), float(tnr)


def bacc(s, y, t, w=None):
    return float(np.mean(rates(s, y, t, w)))


def best_threshold(s, y):
    """Threshold maximizing balanced accuracy (predict supported if score >= t)."""
    o = np.argsort(-s, kind="mergesort")
    s_, y_ = s[o], y[o]
    tp = np.cumsum(y_); fp = np.cumsum(1 - y_)
    P, N = y_.sum(), len(y_) - y_.sum()
    last = np.append(s_[1:] != s_[:-1], True)
    ba = 0.5 * (tp / P + (N - fp) / N)
    ba[~last] = -1
    i = int(np.argmax(ba))
    return float(s_[i])


def boot_weights(cl):
    """Cluster bootstrap: multiplicity of each target's cluster in one resample."""
    draw = np.bincount(rng.integers(0, ncl, ncl), minlength=ncl)
    return draw[cl].astype(float)


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


W = np.stack([boot_weights(d.cl.values) for _ in range(B)])  # B x n, shared by all statistics (paired)


def view(mask, v):
    m = mask & d[v].notna().values
    return d[v].values[m].astype(float), d.y.values[m], m


# ---------------------------------------------------------------- step 0: composition
comp = (d.groupby("genre").agg(targets=("id", "size"), unsupported=("y", lambda s: int((1 - s).sum())),
                               sources=("source_cluster_id", "nunique"), datasets=("dataset", "nunique"),
                               qa=("task", lambda s: int((s == "qa").sum())), src_med=("src_tokens", "median"))
        .reindex(GENRES))
comp["unsup_rate"] = comp.unsupported / comp.targets
ds_list = d.groupby("genre").dataset.apply(lambda s: ", ".join(f"{k} ({v:,})" for k, v in s.value_counts().items()))
lenx = pd.crosstab(d.genre, d.src_bin).reindex(index=GENRES, columns=BINS).fillna(0).astype(int)
negx = pd.crosstab(d.genre[d.y == 0], d.src_bin[d.y == 0]).reindex(index=GENRES, columns=BINS).fillna(0).astype(int)
num["composition"] = {g: {**{k: (float(v) if k in ("unsup_rate", "src_med") else int(v)) for k, v in comp.loc[g].items()},
                          "datasets_list": ds_list[g], "by_bin": lenx.loc[g].to_dict()} for g in GENRES}
gen_missing = d.groupby("dataset").generator.apply(lambda s: float(s.isna().mean()))
num["generator_missing_by_dataset"] = gen_missing.to_dict()
nonchk_all = pd.read_csv(TAB / "targets.csv", usecols=["genre", "noncheckable"]).groupby("genre").noncheckable.sum()
num["noncheckable_by_genre"] = {g: int(nonchk_all.get(g, 0)) for g in GENRES}

# ---------------------------------------------------------------- A1: per-genre quality
pooled_t = {}
A1 = {}
for v in VER:
    s, y, m = view(np.ones(len(d), bool), v)
    pooled_t[v] = best_threshold(s, y)
    A1[v] = {"pooled": {"auroc": auroc(s, y), "bacc": bacc(s, y, pooled_t[v]), "coverage": float(m.mean()),
                        "threshold": pooled_t[v]}}
    for g in GENRES:
        gm = (d.genre == g).values
        s, y, m = view(gm, v)
        tg = best_threshold(s, y)
        w = W[:, m]
        au_b = [auroc(s, y, wb) for wb in w]
        ba_b = [bacc(s, y, pooled_t[v], wb) for wb in w]
        tpr, tnr = rates(s, y, pooled_t[v])
        # failures counted as wrong: an unscored target is a wrong decision in its own class
        yy = d.y.values[gm]; sc = d[v].values[gm].astype(float)
        p = np.where(np.isnan(sc), 1 - yy, sc >= pooled_t[v])
        ba_fail = 0.5 * (p[yy == 1].mean() + (1 - p[yy == 0]).mean())
        A1[v][g] = {"n": int(m.sum()), "coverage": float(m.sum() / gm.sum()),
                    "auroc": auroc(s, y), "auroc_ci": ci(au_b),
                    "bacc_pooled_t": bacc(s, y, pooled_t[v]), "bacc_pooled_t_ci": ci(ba_b),
                    "bacc_genre_t": bacc(s, y, tg), "genre_t": tg,
                    "tpr_pooled_t": tpr, "tnr_pooled_t": tnr, "bacc_fail_as_wrong": float(ba_fail)}
num["A1"] = A1
num["pooled_thresholds"] = pooled_t

# spread across genres per verifier, with bootstrap CI on max-min AUROC
spread = {}
for v in VER:
    per_b = []
    for b in range(0, B, 5):  # 200 resamples are enough for an interval on a range
        vals = []
        for g in GENRES:
            s, y, m = view((d.genre == g).values, v)
            vals.append(auroc(s, y, W[b, m]))
        per_b.append(max(vals) - min(vals))
    au = [A1[v][g]["auroc"] for g in GENRES]
    ba = [A1[v][g]["bacc_pooled_t"] for g in GENRES]
    spread[v] = {"auroc_range": max(au) - min(au), "auroc_range_ci": ci(per_b),
                 "auroc_best": GENRES[int(np.argmax(au))], "auroc_worst": GENRES[int(np.argmin(au))],
                 "bacc_range": max(ba) - min(ba)}
num["A1_spread"] = spread

# ---------------------------------------------------------------- A2: within length strata
A2 = {}
for v in VER:
    A2[v] = {}
    for g in GENRES:
        for bn in BINS:
            gm = ((d.genre == g) & (d.src_bin == bn)).values
            s, y, m = view(gm, v)
            if m.sum() >= MIN_CELL and (y == 0).sum() >= MIN_NEG and (y == 1).sum() >= MIN_NEG:
                A2[v][f"{g}|{bn}"] = {"n": int(m.sum()), "auroc": auroc(s, y), "bacc": bacc(s, y, pooled_t[v])}
num["A2"] = A2
# genre gaps inside each bin: max-min AUROC among genres with a valid cell
A2_gap = {}
for v in VER:
    A2_gap[v] = {}
    for bn in BINS:
        cells = {g: A2[v][f"{g}|{bn}"]["auroc"] for g in GENRES if f"{g}|{bn}" in A2[v]}
        if len(cells) >= 2:
            A2_gap[v][bn] = {"genres": len(cells), "range": max(cells.values()) - min(cells.values()),
                             "best": max(cells, key=cells.get), "worst": min(cells, key=cells.get)}
num["A2_gap_within_bin"] = A2_gap

# ---------------------------------------------------------------- A3: dataset within genre
A3 = {}
for v in VER:
    A3[v] = {}
    for g in GENRES:
        for ds in sorted(d.dataset[d.genre == g].unique()):
            gm = ((d.genre == g) & (d.dataset == ds)).values
            s, y, m = view(gm, v)
            if m.sum() >= MIN_CELL and (y == 0).sum() >= MIN_NEG and (y == 1).sum() >= MIN_NEG:
                A3[v][f"{g}|{ds}"] = {"n": int(m.sum()), "auroc": auroc(s, y)}
num["A3"] = A3
A3_sum = {}
for v in VER:
    within = []
    for g in GENRES:
        vals = [x["auroc"] for k, x in A3[v].items() if k.startswith(g + "|")]
        if len(vals) >= 2:
            within.append(max(vals) - min(vals))
    ds_means = {g: np.mean([x["auroc"] for k, x in A3[v].items() if k.startswith(g + "|")])
                for g in GENRES if any(k.startswith(g + "|") for k in A3[v])}
    A3_sum[v] = {"mean_within_genre_range": float(np.mean(within)) if within else None,
                 "genres_with_2plus": len(within),
                 "between_genre_range": float(max(ds_means.values()) - min(ds_means.values()))}
num["A3_summary"] = A3_sum

# ---------------------------------------------------------------- A4: rankings
au = pd.DataFrame({v: [A1[v][g]["auroc"] for g in GENRES] for v in VER}, index=GENRES)
pooled_au = pd.Series({v: A1[v]["pooled"]["auroc"] for v in VER})
pooled_best = pooled_au.idxmax()
tau_pool = {g: float(kendalltau(au.loc[g], pooled_au).statistic) for g in GENRES}
tau_mat = pd.DataFrame([[kendalltau(au.loc[a], au.loc[b]).statistic for b in GENRES] for a in GENRES],
                       index=GENRES, columns=GENRES)
regret = {g: {"genre_best": au.loc[g].idxmax(), "regret_auroc": float(au.loc[g].max() - au.loc[g, pooled_best])}
          for g in GENRES}
# probability that the pooled ranking of each verifier pair holds in a genre (bootstrap)
pair_rev = {}
for a, b in itertools.combinations(VER, 2):
    if pooled_au[a] < pooled_au[b]:
        a, b = b, a
    for g in GENRES:
        gm = (d.genre == g).values
        sa, ya, ma = view(gm, a); sb, yb, mb = view(gm, b)
        wins = []
        for bi in range(0, B, 5):
            wins.append(auroc(sa, ya, W[bi, ma]) > auroc(sb, yb, W[bi, mb]))
        pair_rev[f"{a}>{b}|{g}"] = float(np.mean(wins))
sig_rev = {k: p for k, p in pair_rev.items() if p <= 0.025}
num["A4"] = {"pooled_auroc": pooled_au.to_dict(), "pooled_best": pooled_best, "tau_vs_pooled": tau_pool,
             "tau_matrix": tau_mat.round(3).to_dict(), "regret": regret,
             "pairs": len(pair_rev), "significant_reversals": sig_rev,
             "genres_where_pooled_best_is_best": int(sum(r["genre_best"] == pooled_best for r in regret.values()))}

# ---------------------------------------------------------------- A5: thresholds
A5 = {}
for v in VER:
    s_all = d[v].dropna().values.astype(float)
    A5[v] = {}
    for g in GENRES:
        x = A1[v][g]
        A5[v][g] = {"genre_t_quantile": float((s_all < x["genre_t"]).mean()),
                    "pooled_t_quantile": float((s_all < pooled_t[v]).mean()),
                    "bacc_loss": x["bacc_genre_t"] - x["bacc_pooled_t"],
                    "tpr": x["tpr_pooled_t"], "tnr": x["tnr_pooled_t"]}
num["A5"] = A5

# ---------------------------------------------------------------- A6: generator error-rate estimates
A6 = {}
gd = d[d.generator.notna()]
for v in VER:
    rows = []
    for (g, gen), sub in gd.groupby(["genre", "generator"]):
        sub = sub[sub[v].notna()]
        if len(sub) < 200:
            continue
        true = 1 - sub.y.mean()
        est = (sub[v] < pooled_t[v]).mean()
        rows.append({"genre": g, "generator": gen, "n": len(sub), "true": float(true), "est": float(est),
                     "bias": float(est - true)})
    A6[v] = rows
num["A6"] = A6
A6_rank = {}
for v in VER:
    t = pd.DataFrame(A6[v])
    A6_rank[v] = {}
    for g, sub in t.groupby("genre"):
        if len(sub) >= 3:
            A6_rank[v][g] = {"generators": len(sub),
                             "tau_true_vs_est": float(kendalltau(sub.true, sub.est).statistic),
                             "mean_abs_bias": float(sub.bias.abs().mean()), "mean_bias": float(sub.bias.mean())}
num["A6_rank"] = A6_rank

# ---------------------------------------------------------------- A7: cost
cost["genre"] = cost.level.str.split("|").str[0]
c = cost[cost.valid.astype(str) == "True"].groupby(["config", "genre"]).agg(
    att=("attempted", "sum"), sec=("elapsed_s", "sum"), tok=("input_tokens", "sum"))
c["ms_per_target"] = 1000 * c.sec / c.att
c["tokens_per_target"] = c.tok / c.att
A7 = {v: {g: {"ms_per_target": float(c.loc[(v, g), "ms_per_target"]),
              "tokens_per_target": float(c.loc[(v, g), "tokens_per_target"])}
          for g in GENRES if (v, g) in c.index} for v in VER}
num["A7"] = A7
num["src_tokens_per_target"] = d.groupby("genre").src_tokens.mean().reindex(GENRES).to_dict()

# ---------------------------------------------------------------- A9: information profile vs transfer
prof = d[d.L1_share.notna()].copy()
prof["logL1"] = np.log10(prof.L1_share.clip(lower=1e-4))
DIMS = {"logL1": "L1 share (log10)", "L2_places": "L2 places", "n_facts": "atomic facts"}
P = {g: {k: prof.loc[prof.genre == g, k].values for k in DIMS} for g in GENRES}
num["A9_profile"] = {g: {"L1_median": float(prof.loc[prof.genre == g, "L1_share"].median()),
                         "L2_mean": float(P[g]["L2_places"].mean()),
                         "L2_share_2plus": float((P[g]["L2_places"] >= 2).mean()),
                         "facts_mean": float(P[g]["n_facts"].mean()),
                         "traced": int(len(P[g]["logL1"]))} for g in GENRES}
sd = {k: prof[k].std() for k in DIMS}


def w1(a, b):
    qs = np.linspace(0.005, 0.995, 199)
    return float(np.mean(np.abs(np.quantile(a, qs) - np.quantile(b, qs))))


Dprof = pd.DataFrame([[sum(w1(P[a][k], P[b][k]) / sd[k] for k in DIMS) for b in GENRES] for a in GENRES],
                     index=GENRES, columns=GENRES)
# transfer failure between genres (symmetric versions for the Mantel test)
dAU = pd.DataFrame([[np.mean([abs(A1[v][a]["auroc"] - A1[v][b]["auroc"]) for v in VER]) for b in GENRES]
                    for a in GENRES], index=GENRES, columns=GENRES)
# directed threshold transfer: BAcc on b with a's genre threshold, relative to b's own threshold
Tloss = pd.DataFrame(index=GENRES, columns=GENRES, dtype=float)
for a in GENRES:
    for b in GENRES:
        losses = []
        for v in VER:
            s, y, m = view((d.genre == b).values, v)
            losses.append(A1[v][b]["bacc_genre_t"] - bacc(s, y, A1[v][a]["genre_t"]))
        Tloss.loc[a, b] = np.mean(losses)
Tsym = (Tloss + Tloss.T) / 2
dRank = 1 - tau_mat


def mantel(X, Y, exact=True):
    iu = np.triu_indices(len(GENRES), 1)
    x, y = X.values[iu], Y.values[iu]
    r0 = np.corrcoef(x, y)[0, 1]
    hits, total = 0, 0
    for perm in itertools.permutations(range(len(GENRES))):
        Yp = Y.values[np.ix_(perm, perm)][iu]
        hits += np.corrcoef(x, Yp)[0, 1] >= r0 - 1e-12
        total += 1
    return float(r0), hits / total


num["A9_mantel"] = {name: dict(zip(["r", "p_one_sided"], mantel(Dprof, M)))
                    for name, M in {"auroc_gap": dAU, "threshold_loss": Tsym, "rank_disagreement": dRank}.items()}
num["A9_profile_distance"] = Dprof.round(3).to_dict()
num["A9_threshold_transfer_loss"] = Tloss.round(4).to_dict()
num["A9_threshold_asymmetry_mean_abs"] = float(np.abs(Tloss - Tloss.T).values[np.triu_indices(8, 1)].mean())
# within genre: AUROC by L2 places (1 / 2 / 3+)
A9w = {}
for v in VER:
    A9w[v] = {}
    for g in GENRES:
        for lab, lo, hi in [("1", 1, 1), ("2", 2, 2), ("3+", 3, 99)]:
            gm = ((d.genre == g) & d.L2_places.between(lo, hi)).values
            s, y, m = view(gm, v)
            if m.sum() >= MIN_CELL and (y == 0).sum() >= MIN_NEG and (y == 1).sum() >= MIN_NEG:
                A9w[v][f"{g}|{lab}"] = {"n": int(m.sum()), "auroc": auroc(s, y)}
num["A9_within_L2"] = A9w

(OUT / "numbers.json").write_text(json.dumps(num, indent=1, default=float))

# ================================================================= tables
f = lambda x, k=3: f"{x:.{k}f}".lstrip("0") if x == x else "--"


def write(name, s):
    (OUT / name).write_text(s)


# composition
lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
         r"Genre & Targets & Unsupp.\ (\%) & Sources & Datasets & QA & Median source tokens \\", r"\midrule"]
for g in GENRES:
    x = comp.loc[g]
    lines.append(f"{GLABEL[g]} & {int(x.targets):,} & {100*x.unsup_rate:.1f} & {int(x.sources):,} & "
                 f"{int(x.datasets)} & {int(x.qa):,} & {int(x.src_med):,} \\\\")
lines += [r"\midrule", f"All & {len(d):,} & {100*(1-d.y.mean()):.1f} & {d.source_cluster_id.nunique():,} & "
          f"{d.dataset.nunique()} & {int((d.task=='qa').sum()):,} & {int(d.src_tokens.median()):,} \\\\",
          r"\bottomrule", r"\end{tabular}"]
write("tab_composition.tex", "\n".join(lines))

lines = [r"\begin{tabular}{@{}l " + "r " * len(BINS) + "@{}}", r"\toprule",
         "Genre & " + " & ".join(b.replace("<=", r"$\le$").replace(">", "$>$") for b in BINS) + r" \\", r"\midrule"]
for g in GENRES:
    cells = [f"{lenx.loc[g,b]:,}" + ("" if lenx.loc[g, b] == 0 else f" ({negx.loc[g,b]:,})") if lenx.loc[g, b] else "--"
             for b in BINS]
    lines.append(f"{GLABEL[g]} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_length.tex", "\n".join(lines))

# A1 main table: AUROC per genre, then pooled
lines = [r"\begin{tabular}{@{}l " + "c " * (len(GENRES) + 2) + "@{}}", r"\toprule",
         "Verifier & " + " & ".join(GLABEL[g][:5] + ("." if len(g) > 5 else "") for g in GENRES)
         + r" & Pooled & Range \\", r"\midrule"]
for v, name in VER.items():
    vals = [A1[v][g]["auroc"] for g in GENRES]
    hi, lo = np.argmax(vals), np.argmin(vals)
    cells = [(r"\textbf{" + f(x) + "}" if i == hi else r"\underline{" + f(x) + "}" if i == lo else f(x))
             for i, x in enumerate(vals)]
    lines.append(f"{name} & " + " & ".join(cells) + f" & {f(A1[v]['pooled']['auroc'])} & {f(spread[v]['auroc_range'])} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_auroc.tex", "\n".join(lines))

lines = [r"\begin{tabular}{@{}l " + "c " * (len(GENRES) + 1) + "@{}}", r"\toprule",
         "Verifier & " + " & ".join(GLABEL[g][:5] + ("." if len(g) > 5 else "") for g in GENRES) + r" & Pooled \\",
         r"\midrule"]
for v, name in VER.items():
    lines.append(f"{name} & " + " & ".join(f"{f(A1[v][g]['bacc_pooled_t'])}/{f(A1[v][g]['bacc_genre_t'])}"
                                            for g in GENRES) + f" & {f(A1[v]['pooled']['bacc'])} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_bacc.tex", "\n".join(lines))

print(json.dumps({"analysis_targets": len(d), "spread": spread, "A4": {k: num["A4"][k] for k in
                  ("pooled_best", "genres_where_pooled_best_is_best", "tau_vs_pooled")},
                  "mantel": num["A9_mantel"]}, indent=1, default=float))

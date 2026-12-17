# ================================================================== multiple-comparison check (2026-12-13)
# Appended to lines 1-183 of the final RQ1 analysis. Usage (project root):
#   python -u scripts/analyze_mult_20261213.py results/rq1_natural_20261203 results/mult_20261213
# No verifier is run again. For every genre-vs-all-genres comparison of RQ1 (10 verifiers x 8 genres, AUROC, BAcc,
# FNR, FPR) a two-sided bootstrap p-value is taken from the same paired source-cluster resamples as the intervals,
# p = min(1, 2 * min(share of resampled differences <= 0, share >= 0)), with the (B+1) correction. Benjamini-Hochberg
# (FDR 5%) and Holm (FWER 5%) are applied within each metric family of 80 tests, and over all 320 tests.
VER10 = [c for c, _ in VER]
NAMEALL = dict(NAMES)
SC = {c: d[c].values.astype(float) for c in VER10}
OK = {c: ~np.isnan(SC[c]) for c in VER10}
PRED = {c: oof_decisions(SC[c], OK[c]) for c in VER10}
print("decisions done", flush=True)


def allm(c, m):
    tpr, tnr, tpr_b, tnr_b = rates(PRED[c], m)
    a, a_b = auroc(SC[c], m)
    return {"auroc": (100 * a, 100 * a_b), "bacc": (50 * (tpr + tnr), 50 * (tpr_b + tnr_b)),
            "fnr": (100 * (1 - tpr), 100 * (1 - tpr_b)), "fpr": (100 * (1 - tnr), 100 * (1 - tnr_b))}


def pval(diff_b):
    diff_b = diff_b[np.isfinite(diff_b)]
    nb = len(diff_b)
    lo, hi = ((diff_b <= 0).sum() + 1) / (nb + 1), ((diff_b >= 0).sum() + 1) / (nb + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def bh(p, q=0.05):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    thr = q * np.arange(1, n + 1) / n
    passed = p[o] <= thr
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    out = np.zeros(n, bool); out[o[:k]] = True
    return out


def holm(p, a=0.05):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    out = np.zeros(n, bool)
    for r, i in enumerate(o):
        if p[i] <= a / (n - r):
            out[i] = True
        else:
            break
    return out


rows = []
for c in VER10:
    va = allm(c, ALL)
    for g in GENRES:
        vg = allm(c, GM[g])
        for k in ["auroc", "bacc", "fnr", "fpr"]:
            db = vg[k][1] - va[k][1]
            rows.append({"verifier": NAMEALL[c], "genre": g, "metric": k, "genre_value": vg[k][0], "all_value": va[k][0],
                         "ci_sig": bool(sig(db)), "p": pval(db)})
R = pd.DataFrame(rows)
R["bh_metric"] = False; R["holm_metric"] = False
for k in ["auroc", "bacc", "fnr", "fpr"]:
    m = (R.metric == k).values
    R.loc[m, "bh_metric"] = bh(R.p[m].values); R.loc[m, "holm_metric"] = holm(R.p[m].values)
R["bh_all"] = bh(R.p.values); R["holm_all"] = holm(R.p.values)
R.to_csv(OUT / "rq1_genre_tests.csv", index=False)
summ = {k: {"tests": int((R.metric == k).sum()), "ci_sig": int(R.ci_sig[R.metric == k].sum()),
            "p_lt_05": int((R.p[R.metric == k] < 0.05).sum()), "bh": int(R.bh_metric[R.metric == k].sum()),
            "holm": int(R.holm_metric[R.metric == k].sum())} for k in ["auroc", "bacc", "fnr", "fpr"]}
summ["all"] = {"tests": len(R), "ci_sig": int(R.ci_sig.sum()), "bh": int(R.bh_all.sum()), "holm": int(R.holm_all.sum())}
# drops counted as in RQ1 (AUROC or BAcc significantly lower), before and after BH within metric
drop = lambda col: int(R[(R.metric.isin(["auroc", "bacc"])) & R[col] & (R.genre_value < R.all_value)]
                       .groupby(["verifier", "genre"]).size().shape[0])
summ["drops_auroc_or_bacc"] = {"ci": drop("ci_sig"), "bh": drop("bh_metric"), "holm": drop("holm_metric")}
(OUT / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))

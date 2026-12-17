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

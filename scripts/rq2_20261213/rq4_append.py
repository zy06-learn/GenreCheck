
# ================================================================== RQ4 combinations of existing verifiers (2026-12-13)
# Appended to lines 1-183 of the final RQ1 analysis. Usage (project root, after RQ3):
#   python -u scripts/analyze_rq4_20261213.py results/rq1_natural_20261203 results/rq4_20261213
# Nine local verifiers; every choice (verifier, threshold, router cell, cascade band) is fit on four RQ1 folds
# (split by source) and applied to the fifth, so each target is decided once out of fold. Latency per target: the
# measured per-target latency of the verifier in the target's genre x length cell; cascades add the latencies of both
# stages for deferred targets; the label-free router feature (lexical coverage against the whole source) adds its
# measured computing time. Outputs: oracle.csv, combos_genre.csv, combos_summary.csv, cascades_all.csv, choices.csv,
# newgenre.csv, feature_time.json
import time
ROOT = TAB.parent.parent
VER10 = [c for c, _ in VER]
LOC9 = [c for c in VER10 if c not in API]
CLAUDE = [c for c in VER10 if c in API][0]
NAMEALL = dict(NAMES)
TOL = 2.0
BIN = d.src_bin.values
GEN = d.genre.values
SC = {c: d[c].values.astype(float) for c in VER10}
OK = {c: ~np.isnan(SC[c]) for c in VER10}
LATC = {c: {(g, b): latency(c, [g], [b]) for g in GENRES for b in BINS} for c in LOC9}
LAT = {c: np.array([LATC[c][(g, b)] if LATC[c][(g, b)] is not None else np.nan for g, b in zip(GEN, BIN)]) for c in LOC9}
assert all(not np.isnan(LAT[c]).any() for c in LOC9)
RQ1PRED = {c: oof_decisions(SC[c], OK[c]) for c in VER10}
THR = {c: [best_threshold(SC[c][OK[c] & (fold != k)], y[OK[c] & (fold != k)]) for k in range(K)] for c in LOC9}


def bacc_pt(pred, m):
    m = m & ~np.isnan(pred)
    p, yy = pred[m] == 1, y[m]
    if (yy == 1).sum() == 0 or (yy == 0).sum() == 0:
        return np.nan
    return 50 * (p[yy == 1].mean() + (~p[yy == 0]).mean())


def dec(c, thr, m):
    out = np.full(len(d), np.nan)
    mm = m & OK[c]
    out[mm] = SC[c][mm] >= thr
    return out


def enough(m):
    return m.sum() >= MIN_CELL and (y[m] == 1).sum() >= MIN_CLASS and (y[m] == 0).sum() >= MIN_CLASS


# ---------------------------------------------------------------- oracle (complementarity)
dm = pd.read_csv(ROOT / "results/rq2_dimensions_20261204/dimensions.csv")
i2 = pd.read_csv(ROOT / "results/rq2_i2_context_v2_full_20261209/i2_context.csv")
i3 = pd.read_csv(ROOT / "results/rq2_i3_numbers_v3_20261209/i3_numbers.csv")
Xd = d[["id"]].merge(dm[["id", "L1a_share", "L2b_span_ratio", "I1_cov_src", "I1_cov_doc"]], on="id", how="left") \
    .merge(i2[["id", "I2_tgt", "I2_src_share"]], on="id", how="left").merge(i3[["id", "I3_src"]], on="id", how="left")
COMMON = Xd.L1a_share.notna().values
l1 = Xd.L1a_share.values
s1 = np.full(len(d), None, object)
for x in BINS:
    mm = COMMON & (BIN == x)
    q1, q2 = np.quantile(l1[mm], [1 / 3, 2 / 3])
    s1[mm] = np.where(l1[mm] <= q1, "low", np.where(l1[mm] <= q2, "mid", "high"))
l2 = Xd.L2b_span_ratio.values
med2 = np.median(l2[COMMON & (l2 > 0)])
i1 = Xd.I1_cov_src.values
c1, c2 = np.quantile(i1[COMMON], [1 / 3, 2 / 3])
HARD = {"L1 low density": COMMON & (s1 == "low"), "L2 span above median": COMMON & (l2 > med2),
        "I1 low coverage": COMMON & (i1 <= c1), "I2 target needs context": COMMON & (Xd.I2_tgt.values == 1),
        "I2 all source units": COMMON & (Xd.I2_src_share.values == 1), "I3 derived": COMMON & (Xd.I3_src.values == "not_in_set")}
corr = np.stack([(RQ1PRED[c] == y) & ~np.isnan(RQ1PRED[c]) for c in LOC9])
ORA = corr.any(0).astype(float)
orows = []
for name, m in [("all", ALL)] + [(f"genre:{g}", GM[g]) for g in GENRES] + [(f"stratum:{k}", v) for k, v in HARD.items()]:
    tpr, tnr, tpr_b, tnr_b = rates(np.where(y == 1, ORA, 1 - ORA), m)
    ob = 50 * (tpr_b + tnr_b); op = 50 * (tpr + tnr)
    sing = {c: rates(RQ1PRED[c], m) for c in LOC9}
    sb = {c: 50 * (v[2] + v[3]) for c, v in sing.items()}
    sp = {c: 50 * (v[0] + v[1]) for c, v in sing.items()}
    best = max(sp, key=sp.get)
    cl = rates(RQ1PRED[CLAUDE], m)
    gap = ob - np.max(np.stack(list(sb.values())), 0)
    orows.append({"set": name, "n": int(m.sum()), "oracle_bacc": op, "best_single": NAMEALL[best], "best_single_bacc": sp[best],
                  "gap": op - sp[best], "gap_lo": ci(gap)[0], "gap_hi": ci(gap)[1], "claude_bacc": 50 * (cl[0] + cl[1]),
                  "all_wrong_share": float(100 * (~corr[:, m].any(0)).mean()),
                  "all_right_share": float(100 * corr[:, m].all(0).mean())})
pd.DataFrame(orows).to_csv(OUT / "oracle.csv", index=False)
print("oracle done", flush=True)

# ---------------------------------------------------------------- label-free feature: lexical coverage against the source
def frag_cov(a, s):
    """extractive fragment coverage (Grusky et al., 2018): greedy longest shared fragments, left to right"""
    if not a:
        return 0.0
    cov, i = 0, 0
    pos = {}
    for j, w in enumerate(s):
        pos.setdefault(w, []).append(j)
    while i < len(a):
        best = 0
        for j in pos.get(a[i], []):
            k = 0
            while i + k < len(a) and j + k < len(s) and a[i + k] == s[j + k]:
                k += 1
            best = max(best, k)
        if best:
            cov += best; i += best
        else:
            i += 1
    return cov / len(a)


rec = {}
for line in open(ROOT / "data/benchmark_v2/natural_20261116.jsonl"):
    r = json.loads(line)
    rec[r["id"]] = r
ids = d.id.values[np.random.default_rng(SEED).choice(len(d), 2000, replace=False)]
t0 = time.perf_counter()
for i_ in ids:
    r = rec[i_]
    srcs = json.loads(r["sources"]) if isinstance(r["sources"], str) else r["sources"]
    frag_cov(r["summary"].lower().split(), " ".join(srcs).lower().split())
FEAT_MS = 1000 * (time.perf_counter() - t0) / len(ids)
(OUT / "feature_time.json").write_text(json.dumps({"ms_per_target": FEAT_MS, "n": len(ids)}))
print("feature ms/target", FEAT_MS, flush=True)
idoc = Xd.I1_cov_doc.values
t1, t2 = np.nanquantile(idoc, [1 / 3, 2 / 3])
ITER = np.where(np.isnan(idoc), "mid", np.where(idoc <= t1, "low", np.where(idoc <= t2, "mid", "high")))

# ---------------------------------------------------------------- unit-based selection (genre, group, cell, cell x feature)
groups = json.loads((ROOT / "results/rq3_20261213b/groups.json").read_text())["bacc_main"]["groups"]
GROUP = {g: i for i, gr in enumerate(groups) for g in gr["genres"]}
UNITS = {"genre": GEN.astype(object), "group": np.array([f"group{GROUP[g]}" for g in GEN], object),
         "cell": (d.genre + "|" + d.src_bin).values.astype(object),
         "cellfeat": (d.genre + "|" + d.src_bin + "|" + pd.Series(ITER)).values.astype(object)}
PARENT = {"genre": None, "group": None, "cell": "genre", "cellfeat": "cell"}
choices = []


def fit_unit(c, m):
    thr = best_threshold(SC[c][m & OK[c]], y[m & OK[c]])
    return thr, bacc_pt(dec(c, thr, m), m)


def select(unit, mode, k, fallback=None):
    """returns dict unit_value -> (config, threshold), fit on folds != k"""
    u = UNITS[unit]
    tr = fold != k
    out = {}
    for val in np.unique(u):
        m = tr & (u == val)
        if not enough(m):
            continue
        fits = {c: fit_unit(c, m) for c in LOC9}
        bestq = max(v[1] for v in fits.values())
        if mode == "quality":
            c = max(fits, key=lambda c: fits[c][1])
        else:  # fastest within TOL of the best on the training targets of the unit
            okc = [c for c in fits if fits[c][1] >= bestq - TOL]
            c = min(okc, key=lambda c: LAT[c][m].mean())
        out[val] = (c, fits[c][0])
    return out


def run_units(unit, mode, extra_ms=0.0):
    pred = np.full(len(d), np.nan)
    lat = np.full(len(d), np.nan)
    for k in range(K):
        te = fold == k
        chain = [unit]
        while PARENT[chain[-1]]:
            chain.append(PARENT[chain[-1]])
        sels = {un: select(un, mode, k) for un in chain}
        done = np.zeros(len(d), bool)
        for un in chain:
            for val, (c, thr) in sels[un].items():
                m = te & (UNITS[un] == val) & ~done
                pred[m & OK[c]] = SC[c][m & OK[c]] >= thr
                lat[m] = LAT[c][m] + extra_ms
                done |= m
                choices.append({"combo": f"{unit}-{mode}", "fold": k, "level": un, "unit": val, "config": NAMEALL[c],
                                "n_test": int(m.sum())})
        assert done[te].all(), (unit, k, int((~done[te]).sum()))
    return pred, lat


def run_global(mode):
    pred = np.full(len(d), np.nan); lat = np.full(len(d), np.nan)
    for k in range(K):
        tr, te = fold != k, fold == k
        q = {c: bacc_pt(dec(c, THR[c][k], tr), tr) for c in LOC9}
        if mode == "quality":
            c = max(q, key=q.get)
        else:
            c = min([c for c in q if q[c] >= max(q.values()) - TOL], key=lambda c: LAT[c][tr].mean())
        m = te & OK[c]
        pred[m] = SC[c][m] >= THR[c][k]
        lat[te] = LAT[c][te]
        choices.append({"combo": f"global-{mode}", "fold": k, "level": "all", "unit": "all", "config": NAMEALL[c],
                        "n_test": int(te.sum())})
    return pred, lat


COMBOS = {}
COMBOS["Global choice"] = run_global("quality")
COMBOS["Global choice, fast"] = run_global("fast")
COMBOS["Selection by genre"] = run_units("genre", "quality")
COMBOS["Selection by genre, fast"] = run_units("genre", "fast")
COMBOS["Selection by group"] = run_units("group", "quality")
COMBOS["Routing by genre and length"] = run_units("cell", "quality")
COMBOS["Routing by genre and length, fast"] = run_units("cell", "fast")
COMBOS["Routing with lexical coverage"] = run_units("cellfeat", "quality", FEAT_MS)
COMBOS["Routing with lexical coverage, fast"] = run_units("cellfeat", "fast", FEAT_MS)
print("units done", flush=True)

# ---------------------------------------------------------------- cascades
LATALL = {c: latency(c) for c in LOC9}
PAIRS = [(f, s) for f in LOC9 for s in LOC9 if f != s and LATALL[f] < LATALL[s]]
QS = [0.2, 0.4, 0.6, 0.8]


def cascade(f, s, q, k):
    """decisions on all targets with the band fit on folds != k"""
    tr = (fold != k) & OK[f]
    srt = np.sort(SC[f][tr])
    u = np.searchsorted(srt, np.where(OK[f], SC[f], 0), side="right") / len(srt)
    ut = np.searchsorted(srt, THR[f][k], side="right") / len(srt)
    dist = np.abs(u - ut)
    delta = np.quantile(dist[tr], q)
    defer = (dist < delta) | ~OK[f]
    pred = np.where(defer, np.where(OK[s], SC[s] >= THR[s][k], np.nan), SC[f] >= THR[f][k]).astype(float)
    pred[~defer & ~OK[f]] = np.nan
    lat = LAT[f] + defer * LAT[s]
    return pred, lat, defer


crows = []
CAS = {}
for f, s in PAIRS:
    for q in QS:
        pred = np.full(len(d), np.nan); lat = np.full(len(d), np.nan); dfr = np.zeros(len(d), bool)
        trw = []
        for k in range(K):
            p, l, de = cascade(f, s, q, k)
            te, tr = fold == k, fold != k
            pred[te], lat[te], dfr[te] = p[te], l[te], de[te]
            trw.append(min(bacc_pt(p, tr & GM[g]) for g in GENRES))
        CAS[(f, s, q)] = (pred, lat, np.mean(trw))
        crows.append({"fast": NAMEALL[f], "strong": NAMEALL[s], "defer": q, "train_worst_bacc": float(np.mean(trw)),
                      "deferred_share": float(dfr.mean()), "bacc": bacc_pt(pred, ALL), "latency_ms": float(lat.mean()),
                      **{f"bacc:{g}": bacc_pt(pred, GM[g]) for g in GENRES},
                      **{f"lat:{g}": float(lat[GM[g]].mean()) for g in GENRES}})
pd.DataFrame(crows).to_csv(OUT / "cascades_all.csv", index=False)
# cascade chosen on the training folds by worst-genre BAcc (choice per fold)
pred = np.full(len(d), np.nan); lat = np.full(len(d), np.nan)
for k in range(K):
    tr, te = fold != k, fold == k
    best, bv = None, -1
    for (f, s, q) in CAS:
        p, l, _ = cascade(f, s, q, k)
        v = min(bacc_pt(p, tr & GM[g]) for g in GENRES)
        if v > bv:
            best, bv = (f, s, q), v
    p, l, _ = cascade(*best, k)
    pred[te], lat[te] = p[te], l[te]
    choices.append({"combo": "cascade", "fold": k, "level": "all", "unit": f"defer {best[2]}", "config": f"{NAMEALL[best[0]]} -> {NAMEALL[best[1]]}",
                    "n_test": int(te.sum())})
COMBOS["Cascade"] = (pred, lat)
print("cascades done", flush=True)
pd.DataFrame(choices).to_csv(OUT / "choices.csv", index=False)

# ---------------------------------------------------------------- evaluation per genre against the single-verifier frontier
SING = {NAMEALL[c]: (RQ1PRED[c], LAT[c]) for c in LOC9}
SB = {}
for nm, (p, l) in SING.items():
    for g in GENRES:
        tpr, tnr, tpr_b, tnr_b = rates(p, GM[g])
        SB[(nm, g)] = (50 * (tpr + tnr), 50 * (tpr_b + tnr_b), float(l[GM[g]].mean()))


def frontier_at(g, t):
    """(point, boot) of the best single verifier on genre g with latency <= t"""
    cand = [nm for nm in SING if SB[(nm, g)][2] <= t * (1 + 1e-9)]
    if not cand:
        return np.nan, np.full(B, np.nan)
    return max(SB[(nm, g)][0] for nm in cand), np.max(np.stack([SB[(nm, g)][1] for nm in cand]), 0)


grows, srows, GB = [], [], {}
ALLC = {**{f"single: {k}": v for k, v in SING.items()}, **COMBOS}
for nm, (p, l) in ALLC.items():
    for g in GENRES:
        tpr, tnr, tpr_b, tnr_b = rates(p, GM[g])
        bp, bb = 50 * (tpr + tnr), 50 * (tpr_b + tnr_b)
        GB[(nm, g)] = bb
        lt = float(l[GM[g]].mean())
        fp, fb = frontier_at(g, lt)
        bestg = max(SING, key=lambda s_: SB[(s_, g)][0])
        db = SB[(bestg, g)][1] - bb
        grows.append({"combo": nm, "genre": g, "bacc": bp, "bacc_lo": ci(bb)[0], "bacc_hi": ci(bb)[1],
                      "fnr": 100 * (1 - tpr), "fpr": 100 * (1 - tnr), "latency_ms": lt,
                      "frontier_gap": bp - fp, "frontier_gap_lo": ci(bb - fb)[0], "frontier_gap_hi": ci(bb - fb)[1],
                      "on_or_beyond": bool(bp >= fp - 1e-9), "best_single": bestg, "best_single_bacc": SB[(bestg, g)][0],
                      "best_single_ms": SB[(bestg, g)][2], "below_best": SB[(bestg, g)][0] - bp,
                      "below_best_hi": ci(db)[1], "within_tol": bool(ci(db)[1] < TOL),
                      "efficient": bool(ci(db)[1] < TOL and lt <= SB[(bestg, g)][2] * (1 + 1e-9))})
gr = pd.DataFrame(grows)
for nm in ALLC:
    z = gr[gr.combo == nm].set_index("genre")
    wb = np.min(np.stack([GB[(nm, g)] for g in GENRES]), 0)
    wglob = np.min(np.stack([GB[("Global choice", g)] for g in GENRES]), 0)
    dw = wb - wglob
    worse = [g for g in GENRES if np.nanpercentile(GB[(nm, g)] - GB[("Global choice", g)], 97.5) < 0]
    p, l = ALLC[nm]
    tpr, tnr, _, _ = rates(p, ALL)
    srows.append({"combo": nm, "worst_genre": z.bacc.idxmin(), "worst_bacc": z.bacc.min(), "worst_lo": ci(wb)[0],
                  "worst_hi": ci(wb)[1], "d_worst_vs_global": z.bacc.min() - gr[(gr.combo == "Global choice")].bacc.min(),
                  "d_worst_lo": ci(dw)[0], "d_worst_hi": ci(dw)[1], "d_worst_sig": sig(dw),
                  "n_on_frontier": int(z.on_or_beyond.sum()), "n_within_tol": int(z.within_tol.sum()),
                  "n_efficient": int(z.efficient.sum()), "genres_worse_than_global": " ".join(worse),
                  "bacc_all": 50 * (tpr + tnr), "latency_all_ms": float(l.mean())})
gr.to_csv(OUT / "combos_genre.csv", index=False)
pd.DataFrame(srows).to_csv(OUT / "combos_summary.csv", index=False)
cl = []
for g in GENRES:
    tpr, tnr, tpr_b, tnr_b = rates(RQ1PRED[CLAUDE], GM[g])
    cl.append({"genre": g, "claude_bacc": 50 * (tpr + tnr)})
pd.DataFrame(cl).to_csv(OUT / "claude_reference.csv", index=False)
print(pd.DataFrame(srows).to_string(), flush=True)

# ---------------------------------------------------------------- new genre: verifier of its transfer group, without its labels
nrows = []
for g in GENRES:
    others = [x for x in groups[GROUP[g]]["genres"] if x != g]
    src = np.isin(GEN, others) if others else ~GM[g]
    fits = {c: fit_unit(c, src) for c in LOC9}
    c = max(fits, key=lambda c: fits[c][1])
    p = dec(c, fits[c][0], GM[g])
    tpr, tnr, tpr_b, tnr_b = rates(p, GM[g])
    own = gr[(gr.combo == "Selection by genre") & (gr.genre == g)].iloc[0]
    glob = gr[(gr.combo == "Global choice") & (gr.genre == g)].iloc[0]
    dd = 50 * (tpr_b + tnr_b) - GB[("Global choice", g)]
    nrows.append({"genre": g, "source_genres": " ".join(others) if others else "all other genres",
                  "chosen": NAMEALL[c], "bacc": 50 * (tpr + tnr), "latency_ms": float(LAT[c][GM[g]].mean()),
                  "own_labels_bacc": own.bacc, "global_bacc": glob.bacc, "d_vs_global": 50 * (tpr + tnr) - glob.bacc,
                  "d_lo": ci(dd)[0], "d_hi": ci(dd)[1]})
pd.DataFrame(nrows).to_csv(OUT / "newgenre.csv", index=False)
print("done ->", OUT, flush=True)

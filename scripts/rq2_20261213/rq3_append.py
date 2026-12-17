
# ================================================================== RQ3 transfer between genres (2026-12-13)
# Appended to lines 1-183 of the final RQ1 analysis (same targets, folds, bootstrap draws, OOF decisions).
# Usage (project root):
#   python -u scripts/analyze_rq3_20261213.py results/rq1_natural_20261203 results/rq3_20261213b
# Transfer A -> B, in the length bins both genres fill (cells with >= 100 targets and 20 per class); both genres'
# values are averaged over those bins with B's weights. Selection loss: best value on B minus B-value of the verifier
# best on A (re-chosen in every resample), among the 10 main verifiers (and the 9 local ones). Ranking agreement:
# Kendall tau over the 18 local configurations (Qwen3.5-0.8B excluded). Threshold loss: BAcc on B with B's own
# threshold (OOF over the RQ1 folds within B) minus BAcc on B with the threshold fit on A; thresholds fixed at the point
# fit. Pairs without a shared bin use all targets of both genres. Outputs: transfer_pairs.csv, groups.json, mantel.csv,
# matching.csv, logo.csv, distances.csv
import itertools
from scipy.stats import wasserstein_distance
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

ROOT = TAB.parent.parent
VER10 = [c for c, _ in VER]
LOC9 = [c for c in VER10 if c not in API]
NAMEALL = dict(NAMES)
RANK = [c for f, cs in FAMILY.items() for c in cs if c in info and c not in API and c != "judge-qwen3.5-0.8b-aggrefact"]
ALLC = list(dict.fromkeys(VER10 + RANK))
print("rank configs", len(RANK), flush=True)
TOL = 2.0
BIN = d.src_bin.values
SC, PRED = {}, {}
for c in ALLC:
    sv = d[c].values.astype(float)
    ok = ~np.isnan(sv)
    SC[c] = sv
    PRED[c] = np.where(ok, (sv >= 0.5).astype(float), np.nan) if info[c]["binary"] else oof_decisions(sv, ok)


def qm(c, m):
    tpr, tnr, tpr_b, tnr_b = rates(PRED[c], m)
    a = auroc(SC[c], m) if not info[c]["binary"] else (np.nan, np.full(B, np.nan))
    return {"bacc": (100 * (tpr + tnr) / 2, 100 * (tpr_b + tnr_b) / 2), "auroc": (100 * a[0], 100 * a[1])}


QC = {c: {k: qm(c, CELL[k]) for k in ELIG} for c in ALLC}
QG = {c: {g: qm(c, GM[g]) for g in GENRES} for c in ALLC}
print("cell metrics done", flush=True)


def shared(a, b):
    return [x for x in BINS if (a, x) in ELIG and (b, x) in ELIG]


def vals(c, g, bins, wts, m):
    """(point, boot) of genre g over bins with weights wts; bins None -> whole genre"""
    if bins is None:
        return QG[c][g][m]
    return (sum(w * QC[c][(g, x)][m][0] for x, w in zip(bins, wts)),
            sum(w * QC[c][(g, x)][m][1] for x, w in zip(bins, wts)))


def sel_loss(A, Bg, bins, wts, m, cands):
    qa = [vals(c, A, bins, wts, m) for c in cands]
    qb = [vals(c, Bg, bins, wts, m) for c in cands]
    pa, pb = np.array([x[0] for x in qa]), np.array([x[0] for x in qb])
    ba, bb = np.stack([x[1] for x in qa]), np.stack([x[1] for x in qb])
    loss = pb.max() - pb[pa.argmax()]
    lb = bb.max(0) - bb[ba.argmax(0), np.arange(B)]
    return float(loss), lb, cands[int(pa.argmax())], cands[int(pb.argmax())]


def taus(A, Bg, bins, wts, m):
    cs = [c for c in RANK if not info[c]["binary"]] if m == "auroc" else RANK
    qa = [vals(c, A, bins, wts, m) for c in cs]
    qb = [vals(c, Bg, bins, wts, m) for c in cs]
    t = kendalltau([x[0] for x in qa], [x[0] for x in qb])[0]
    ba, bb = np.stack([x[1] for x in qa]), np.stack([x[1] for x in qb])
    tb = np.array([kendalltau(ba[:, i], bb[:, i])[0] for i in range(B)])
    return float(t), tb


def bacc_thr(c, m, thr):
    """point BAcc (x100) and boot of fixed decisions s >= thr on mask m"""
    s = SC[c]
    pred = np.where(np.isnan(s), np.nan, (s >= thr).astype(float))
    tpr, tnr, tpr_b, tnr_b = rates(pred, m)
    return 100 * (tpr + tnr) / 2, 100 * (tpr_b + tnr_b) / 2


def own_oof(c, m):
    s = SC[c]
    pred = np.full(len(s), np.nan)
    ok = m & ~np.isnan(s)
    for k in range(K):
        fit, app = ok & (fold != k), ok & (fold == k)
        if app.any() and fit.any():
            pred[app] = s[app] >= best_threshold(s[fit], y[fit])
    tpr, tnr, tpr_b, tnr_b = rates(pred, m)
    return 100 * (tpr + tnr) / 2, 100 * (tpr_b + tnr_b) / 2


rows, BOOT = [], {}
for A, Bg in itertools.permutations(GENRES, 2):
    bins = shared(A, Bg)
    ctrl = bool(bins)
    if ctrl:
        nb = np.array([CELL[(Bg, x)].sum() for x in bins], float)
        wts = list(nb / nb.sum())
        mA = GM[A] & np.isin(BIN, bins); mB = GM[Bg] & np.isin(BIN, bins)
    else:
        bins_, wts = None, None
        mA, mB = GM[A], GM[Bg]
    bb = bins if ctrl else None
    r = {"A": A, "B": Bg, "controlled": ctrl, "bins": " ".join(bins) if ctrl else "all",
         "nA": int(mA.sum()), "nB": int(mB.sum())}
    for m in ["bacc", "auroc"]:
        for cname, cands in [("main", VER10), ("local", LOC9)]:
            l, lb, sa, sb = sel_loss(A, Bg, bb, wts, m, cands)
            key = f"{m}_{cname}"
            BOOT[(A, Bg, key)] = lb
            r.update({f"loss_{key}": l, f"loss_{key}_lo": ci(lb)[0], f"loss_{key}_hi": ci(lb)[1],
                      f"best_A_{key}": NAMEALL[sa], f"best_B_{key}": NAMEALL[sb]})
        t, tb = taus(A, Bg, bb, wts, m)
        BOOT[(A, Bg, f"tau_{m}")] = tb
        r.update({f"tau_{m}": t, f"tau_{m}_lo": ci(tb)[0], f"tau_{m}_hi": ci(tb)[1],
                  f"tau_{m}_pos": bool(np.nanpercentile(tb, 2.5) > 0)})
    # threshold loss for each main non-binary verifier
    tl = {}
    for c in VER10:
        if info[c]["binary"]:
            continue
        okA = mA & ~np.isnan(SC[c])
        thrA = best_threshold(SC[c][okA], y[okA])
        po, bo = own_oof(c, mB)
        pa_, ba_ = bacc_thr(c, mB, thrA)
        tl[c] = (po - pa_, bo - ba_)
    sel = [c for c in VER10 if NAMEALL[c] == r["best_A_bacc_main"]][0]
    r.update({"thr_loss_selected": tl[sel][0], "thr_loss_selected_lo": ci(tl[sel][1])[0],
              "thr_loss_selected_hi": ci(tl[sel][1])[1],
              "thr_loss_mean": float(np.mean([v[0] for v in tl.values()])),
              "thr_loss_max": float(max(v[0] for v in tl.values())),
              "thr_loss_max_verifier": NAMEALL[max(tl, key=lambda c: tl[c][0])]})
    for c, v in tl.items():
        r[f"thr_loss:{NAMEALL[c]}"] = v[0]
    r["transfers"] = bool(r["loss_bacc_main_hi"] < TOL and r["tau_bacc_pos"])
    r["transfers_local"] = bool(r["loss_bacc_local_hi"] < TOL and r["tau_bacc_pos"])
    rows.append(r)
    print("pair", A, Bg, flush=True)
tp = pd.DataFrame(rows)
tp.to_csv(OUT / "transfer_pairs.csv", index=False)

# ---------------------------------------------------------------- groups: complete linkage on symmetrized loss
GI = {g: i for i, g in enumerate(GENRES)}


def symmat(key, b=None):
    Mx = np.zeros((8, 8))
    for _, r in tp.iterrows():
        v = r[f"loss_{key}"] if b is None else BOOT[(r.A, r.B, key)][b]
        if not np.isfinite(v):  # resample with an empty class in a cell: keep the point value
            v = r[f"loss_{key}"]
        Mx[GI[r.A], GI[r.B]] = v
    return (Mx + Mx.T) / 2


def clusters(Mx):
    Z = linkage(squareform(Mx, checks=False), "complete")
    return fcluster(Z, t=TOL, criterion="distance")


gout = {}
for key in ["bacc_main", "bacc_local"]:
    lab = clusters(symmat(key))
    groups = [[g for g in GENRES if lab[GI[g]] == k] for k in sorted(set(lab))]
    jac = {i: [] for i in range(len(groups))}
    for b in range(B):
        lb = clusters(symmat(key, b))
        bg = [set(g for g in GENRES if lb[GI[g]] == k) for k in set(lb)]
        for i, gr in enumerate(groups):
            jac[i].append(max(len(set(gr) & x) / len(set(gr) | x) for x in bg))
    gout[key] = {"matrix": symmat(key).round(3).tolist(),
                 "groups": [{"genres": gr, "mean_jaccard": float(np.mean(jac[i])), "stable": bool(np.mean(jac[i]) >= 0.75)}
                            for i, gr in enumerate(groups)]}
(OUT / "groups.json").write_text(json.dumps(gout, indent=1))
print("groups", json.dumps({k: v["groups"] for k, v in gout.items()}), flush=True)

# ---------------------------------------------------------------- distances and Mantel tests
FAM = {"news": "W", "papers": "W", "reports": "W", "web": "W", "meetings": "S", "interviews": "S", "dialogue": "S",
       "narrative": "N"}
prof = pd.read_csv(ROOT / "results/rq2_natural_20261213b/profiles.csv")
PD = ["L1 density", "L2 multi-place share", "L2 span", "I1 coverage", "I2 target needs context", "I2 source share",
      "I3 has numbers", "I3 derived"]
P = prof[prof.dim.isin(PD)].pivot(index="genre", columns="dim", values="d").loc[GENRES, PD]
Pz = ((P - P.mean()) / P.std(ddof=0)).values
dfull_ = pd.read_csv(TAB / "targets.csv")
dfull_ = dfull_[dfull_.noncheckable == 0]
LT = {g: np.log2(dfull_[dfull_.genre == g].src_tokens.clip(lower=1).values) for g in GENRES}
QA = {g: float((d.task[GM[g]] == "qa").mean()) for g in GENRES}
DIST = {"family": np.array([[float(FAM[a] != FAM[b]) for b in GENRES] for a in GENRES]),
        "profile": np.array([[float(np.linalg.norm(Pz[GI[a]] - Pz[GI[b]])) for b in GENRES] for a in GENRES]),
        "length": np.array([[wasserstein_distance(LT[a], LT[b]) for b in GENRES] for a in GENRES]),
        "task": np.array([[abs(QA[a] - QA[b]) for b in GENRES] for a in GENRES])}
TRI = np.triu_indices(8, 1)
pd.DataFrame([{"A": GENRES[i], "B": GENRES[j], **{k: v[i, j] for k, v in DIST.items()}} for i, j in zip(*TRI)]).to_csv(
    OUT / "distances.csv", index=False)
TAUM = np.zeros((8, 8))
for _, r in tp.iterrows():
    TAUM[GI[r.A], GI[r.B]] = 1 - r.tau_bacc
TAUM = (TAUM + TAUM.T) / 2
TARGETS = {"selection loss": symmat("bacc_main"), "1 - tau": TAUM}
PERMS = np.array(list(itertools.permutations(range(8))))


def resid(Mv, Cs):
    X_ = np.column_stack([np.ones(len(Mv))] + Cs)
    return Mv - X_ @ np.linalg.lstsq(X_, Mv, rcond=None)[0]


def mantel(Mx, Dx, ctrl=()):
    """r and exact one-sided permutation p (8! relabelings of Dx); partial: residuals on control distances"""
    a = Mx[TRI]
    if ctrl:
        Cs = [DIST[c][TRI] for c in ctrl]
        a = resid(a, Cs)
        Dr = np.zeros((8, 8)); Dr[TRI] = resid(Dx[TRI], Cs); Dr = Dr + Dr.T
    else:
        Dr = Dx
    r0 = np.corrcoef(a, Dr[TRI])[0, 1]
    rp = np.array([np.corrcoef(a, Dr[np.ix_(p, p)][TRI])[0, 1] for p in PERMS])
    return float(r0), float((rp >= r0 - 1e-12).mean())


mrows = []
for tn, Mx in TARGETS.items():
    for dn in DIST:
        r0, p = mantel(Mx, DIST[dn])
        mrows.append({"target": tn, "distance": dn, "control": "", "r": r0, "p": p})
        if dn in ("family", "profile"):
            r0, p = mantel(Mx, DIST[dn], ("length", "task"))
            mrows.append({"target": tn, "distance": dn, "control": "length, task", "r": r0, "p": p})
pd.DataFrame(mrows).to_csv(OUT / "mantel.csv", index=False)
print(pd.DataFrame(mrows).to_string(), flush=True)

# ---------------------------------------------------------------- profile matching (DiNardo, Fortin and Lemieux 1996)
dm = pd.read_csv(ROOT / "results/rq2_dimensions_20261204/dimensions.csv")
i2 = pd.read_csv(ROOT / "results/rq2_i2_context_v2_full_20261209/i2_context.csv")
i3 = pd.read_csv(ROOT / "results/rq2_i3_numbers_v3_20261209/i3_numbers.csv")
Xd = d[["id"]].merge(dm[["id", "L1a_share", "L2b_span_ratio", "I1_cov_src"]], on="id", how="left") \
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
isr = Xd.I2_src_share.values
STR = {"L1": s1,
       "L2": np.where(l2 == 0, "zero", np.where(l2 <= med2, "low", "high")),
       "I1": np.where(i1 <= c1, "low", np.where(i1 <= c2, "mid", "high")),
       "I2t": np.where(Xd.I2_tgt.values == 1, "yes", "no"),
       "I2s": np.where(isr == 0, "none", np.where(isr < 1, "some", "all")),
       "I3": Xd.I3_src.fillna("na").values}
DEC = COMMON & Xd.I2_tgt.notna().values & Xd.I3_src.notna().values
cols = []
for k, v in STR.items():
    for lv in sorted(set(v[DEC]))[1:]:
        cols.append((v == lv).astype(float))
XB = np.column_stack(cols)


def logit_fit(X_, t):
    X_ = np.column_stack([np.ones(len(X_)), X_])
    beta = np.zeros(X_.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X_ @ beta))
        Hm = X_.T @ (X_ * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X_.shape[1])
        step = np.linalg.solve(Hm, X_.T @ (t - p))
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return np.clip(1 / (1 + np.exp(-X_ @ beta)), 1e-6, 1 - 1e-6)


def wq(c, m, r, metric):
    """weighted (point, boot) BAcc or AUROC (x100) on mask m with target weights r (len m.sum())"""
    w = np.concatenate([r[None], W[:, m] * r[None]])
    if metric == "bacc":
        p, yy = PRED[c][m], y[m]
        ok = ~np.isnan(p)
        w, p, yy = w[:, ok], p[ok] == 1, yy[ok]
        tpr = (w * (p & (yy == 1))).sum(1) / (w * (yy == 1)).sum(1)
        tnr = (w * (~p & (yy == 0))).sum(1) / (w * (yy == 0)).sum(1)
        v = 50 * (tpr + tnr)
    else:
        s, yy = SC[c][m], y[m]
        ok = ~np.isnan(s)
        w, s, yy = w[:, ok], s[ok], yy[ok]
        o = np.argsort(s, kind="mergesort")
        s, yy, w = s[o], yy[o], w[:, o]
        st = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        wn = np.add.reduceat(w * (yy == 0), st, axis=1); wp = np.add.reduceat(w * (yy == 1), st, axis=1)
        below = np.cumsum(wn, 1) - wn
        v = 100 * (wp * (below + 0.5 * wn)).sum(1) / (wp.sum(1) * wn.sum(1))
    return float(v[0]), v[1:]


mrows = []
for A, Bg in itertools.permutations(GENRES, 2):
    bins = shared(A, Bg)
    if not bins:
        continue
    mA = DEC & GM[A] & np.isin(BIN, bins); mB = DEC & GM[Bg] & np.isin(BIN, bins)
    if mA.sum() < 200 or mB.sum() < 200:
        continue
    nA_b = {x: (mA & (BIN == x)).sum() for x in bins}; nB_b = {x: (mB & (BIN == x)).sum() for x in bins}
    rlen = np.array([nB_b[x] / nA_b[x] for x in BIN[mA]])          # length only
    Xp = np.column_stack([XB, np.column_stack([(BIN == x).astype(float) for x in bins[1:]]) if len(bins) > 1 else np.zeros((len(d), 0))])
    pool = mA | mB
    p = logit_fit(Xp[pool], mB[pool].astype(float))
    pB = pd.Series(p, index=np.flatnonzero(pool)).loc[np.flatnonzero(mA)].values
    rdfl = pB / (1 - pB) * (mA.sum() / mB.sum())                   # length + profile
    ess = rdfl.sum() ** 2 / (rdfl ** 2).sum()
    out = {"A": A, "B": Bg, "nA": int(mA.sum()), "nB": int(mB.sum()), "ess": float(ess)}
    for metric in ["bacc", "auroc"]:
        qb = [wq(c, mB, np.ones(mB.sum()), metric) for c in VER10]
        pb, bb = np.array([x[0] for x in qb]), np.stack([x[1] for x in qb])
        for nm, rw in [("length", rlen), ("matched", rdfl)]:
            qa = [wq(c, mA, rw, metric) for c in VER10]
            pa, ba = np.array([x[0] for x in qa]), np.stack([x[1] for x in qa])
            out[f"{metric}_{nm}"] = float(pb.max() - pb[pa.argmax()])
            out[f"{metric}_{nm}_sel"] = NAMEALL[VER10[int(pa.argmax())]]
            out[f"_{metric}_{nm}_b"] = bb.max(0) - bb[ba.argmax(0), np.arange(B)]
        dd = out.pop(f"_{metric}_matched_b") - out.pop(f"_{metric}_length_b")
        out.update({f"{metric}_d": out[f"{metric}_matched"] - out[f"{metric}_length"], f"{metric}_d_lo": ci(dd)[0],
                    f"{metric}_d_hi": ci(dd)[1], f"{metric}_d_sig": sig(dd)})
    mrows.append(out)
pd.DataFrame(mrows).to_csv(OUT / "matching.csv", index=False)
print("matching done", flush=True)

# ---------------------------------------------------------------- leave-one-genre-out prediction from the profile
T = {(r.A, r.B): r.transfers for _, r in tp.iterrows()}
lrows = []
for h in GENRES:
    train = [(a, b) for (a, b) in T if h not in (a, b)]
    dist = lambda a, b: DIST["profile"][GI[a], GI[b]]
    cand = sorted({dist(a, b) for a, b in train})
    best = None
    for th in cand + [max(cand) + 1]:
        pred = [dist(a, b) < th for a, b in train]
        act = [T[(a, b)] for a, b in train]
        tp_ = sum(p and a for p, a in zip(pred, act)); tn_ = sum((not p) and (not a) for p, a in zip(pred, act))
        pos = sum(act); neg = len(act) - pos
        ba = 0.5 * ((tp_ / pos if pos else 1) + (tn_ / neg if neg else 1))
        if best is None or ba > best[0]:
            best = (ba, th)
    for x in GENRES:
        if x == h:
            continue
        lrows.append({"held_out": h, "other": x, "profile_distance": dist(h, x), "threshold": best[1],
                      "predicted": dist(h, x) < best[1], "transfers_x_to_h": T[(x, h)], "transfers_h_to_x": T[(h, x)]})
lg = pd.DataFrame(lrows)
lg.to_csv(OUT / "logo.csv", index=False)
acc = float((lg.predicted == lg.transfers_x_to_h).mean())
base = float(max(lg.transfers_x_to_h.mean(), 1 - lg.transfers_x_to_h.mean()))
(OUT / "logo_summary.json").write_text(json.dumps({"accuracy": acc, "majority_baseline": base}))
print("logo accuracy", acc, "baseline", base, flush=True)
print("done ->", OUT, flush=True)

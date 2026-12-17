# ================================================================== supplementary analyses (2026-12-13)
# Appended to lines 1-183 of the final RQ1 analysis. Usage (project root):
#   python -u scripts/analyze_supp_20261213.py results/rq1_natural_20261203 results/supp_20261213
# No verifier is run again; RQ1 out-of-fold decisions (one pooled threshold) and RQ1 latencies.
#  1 dataset_cells.csv      every verifier on every genre x dataset cell (AUROC, BAcc with CI, FNR, FPR, latency)
#                           latency of a cell = mean over its targets of the verifier's per-target latency in the
#                           target's genre x length cell (latency is measured per genre x length batch)
#  2 within_dataset.csv     genres inside the two datasets that span many genres under one protocol
#                           (unisumeval, msumbench): genre value vs the dataset's value, paired bootstrap
#    within_dataset_corr.json  agreement of these genre differences with the full-benchmark ones (Pearson r, CI)
#  3 shared_failures.csv    targets judged wrongly by all nine local verifiers, by set and label
#  4 examples.jsonl         candidate case-study targets (all nine wrong), with text
ROOT = TAB.parent.parent
VER10 = [c for c, _ in VER]
LOC9 = [c for c in VER10 if c not in API]
CLAUDE = [c for c in VER10 if c in API][0]
NAMEALL = dict(NAMES)
BIN, GEN, DS = d.src_bin.values, d.genre.values, d.dataset.values
SC = {c: d[c].values.astype(float) for c in VER10}
OK = {c: ~np.isnan(SC[c]) for c in VER10}
LATC = {c: {(g, b): latency(c, [g], [b]) for g in GENRES for b in BINS} for c in LOC9}
LAT = {c: np.array([LATC[c][(g, b)] if LATC[c][(g, b)] is not None else np.nan for g, b in zip(GEN, BIN)]) for c in LOC9}
PRED = {c: oof_decisions(SC[c], OK[c]) for c in VER10}
print("decisions done", flush=True)


def metrics(c, m):
    tpr, tnr, tpr_b, tnr_b = rates(PRED[c], m)
    a, a_b = auroc(SC[c], m)
    return {"auroc": 100 * a, "bacc": 50 * (tpr + tnr), "fnr": 100 * (1 - tpr), "fpr": 100 * (1 - tnr)}, \
        100 * a_b, 50 * (tpr_b + tnr_b)


# ---------------------------------------------------------------- 1 genre x dataset cells
rows = []
for g in GENRES:
    for ds in sorted(set(DS[GM[g]])):
        m = GM[g] & (DS == ds)
        for c in VER10:
            v, _, bb = metrics(c, m)
            rows.append({"genre": g, "dataset": ds, "verifier": NAMEALL[c], "n": int(m.sum()),
                         "unsup_share": float(100 * (y[m] == 0).mean()), **v,
                         "bacc_lo": ci(bb)[0], "bacc_hi": ci(bb)[1],
                         "latency_ms": float(np.nanmean(LAT[c][m])) if c in LOC9 else None})
pd.DataFrame(rows).to_csv(OUT / "dataset_cells.csv", index=False)
print("cells done", flush=True)

# ---------------------------------------------------------------- 2 genres within one dataset
full = {}
for c in VER10:
    va, ab, bb = metrics(c, ALL)
    for g in GENRES:
        vg, agb, bgb = metrics(c, GM[g])
        full[(c, g)] = (vg["auroc"] - va["auroc"], vg["bacc"] - va["bacc"], agb - ab, bgb - bb)
rows, corr_rows = [], []
for ds in ["unisumeval", "msumbench"]:
    D = DS == ds
    gl = [g for g in GENRES if (D & GM[g]).sum() >= MIN_CELL and (y[D & GM[g]] == 0).sum() >= MIN_CLASS
          and (y[D & GM[g]] == 1).sum() >= MIN_CLASS]
    xa, xb, fa, fb, xab, xbb, fab, fbb = [], [], [], [], [], [], [], []
    for c in VER10:
        vd, adb, bdb = metrics(c, D)
        for g in gl:
            vg, agb, bgb = metrics(c, D & GM[g])
            da, db = agb - adb, bgb - bdb
            rows.append({"dataset": ds, "genre": g, "verifier": NAMEALL[c], "n": int((D & GM[g]).sum()),
                         "unsup_share": float(100 * (y[D & GM[g]] == 0).mean()), **vg,
                         "ds_auroc": vd["auroc"], "ds_bacc": vd["bacc"], "ds_fnr": vd["fnr"], "ds_fpr": vd["fpr"],
                         "auroc_sig": sig(da), "bacc_sig": sig(db),
                         "auroc_dir": int(np.sign(vg["auroc"] - vd["auroc"])) if sig(da) else 0,
                         "bacc_dir": int(np.sign(vg["bacc"] - vd["bacc"])) if sig(db) else 0,
                         "full_auroc_d": full[(c, g)][0], "full_bacc_d": full[(c, g)][1],
                         "latency_ms": float(np.nanmean(LAT[c][D & GM[g]])) if c in LOC9 else None})
            xa.append(vg["auroc"] - vd["auroc"]); xb.append(vg["bacc"] - vd["bacc"])
            fa.append(full[(c, g)][0]); fb.append(full[(c, g)][1])
            xab.append(da); xbb.append(db); fab.append(full[(c, g)][2]); fbb.append(full[(c, g)][3])

    def rr(x, f, xbt, fbt):
        r = float(np.corrcoef(x, f)[0, 1])
        X, F = np.stack(xbt, 1), np.stack(fbt, 1)
        rb = np.array([np.corrcoef(X[i], F[i])[0, 1] for i in range(B)])
        return r, ci(rb)
    ra, ra_ci = rr(xa, fa, xab, fab)
    rb_, rb_ci = rr(xb, fb, xbb, fbb)
    corr_rows.append({"dataset": ds, "genres": gl, "pairs": len(xa), "r_auroc": ra, "r_auroc_ci": ra_ci,
                      "r_bacc": rb_, "r_bacc_ci": rb_ci})
pd.DataFrame(rows).to_csv(OUT / "within_dataset.csv", index=False)
(OUT / "within_dataset_corr.json").write_text(json.dumps(corr_rows, indent=1))
print("within-dataset done", corr_rows, flush=True)

# ---------------------------------------------------------------- 3 shared failures
corr = np.stack([(PRED[c] == y) & ~np.isnan(PRED[c]) for c in LOC9])
AW = ~corr.any(0)
CR = (PRED[CLAUDE] == y) & ~np.isnan(PRED[CLAUDE])
TASK = d.task.values
sets = [("all", ALL)] + [(f"genre:{g}", GM[g]) for g in GENRES] + \
       [(f"dataset:{x}", DS == x) for x in sorted(set(DS))] + [(f"task:{t}", TASK == t) for t in sorted(set(TASK))] + \
       [(f"genre_dataset:{g}|{x}", GM[g] & (DS == x)) for g in GENRES for x in sorted(set(DS[GM[g]]))]
rows = []
for name, m in sets:
    a = AW & m
    rows.append({"set": name, "n": int(m.sum()), "all_wrong": int(a.sum()), "all_wrong_share": float(100 * a.sum() / m.sum()),
                 "supported_share_of_all_wrong": float(100 * (y[a] == 1).mean()) if a.any() else None,
                 "all_wrong_share_supported": float(100 * (a & (y == 1)).sum() / max((m & (y == 1)).sum(), 1)),
                 "all_wrong_share_unsupported": float(100 * (a & (y == 0)).sum() / max((m & (y == 0)).sum(), 1)),
                 "claude_right_share_of_all_wrong": float(100 * CR[a].mean()) if a.any() else None})
pd.DataFrame(rows).to_csv(OUT / "shared_failures.csv", index=False)
print("shared failures done", flush=True)

# ---------------------------------------------------------------- 4 case-study candidates
want = set()
r_ = np.random.default_rng(SEED)
for g, lab in [("web", 1), ("web", 0), ("dialogue", 1), ("dialogue", 0), ("papers", 0), ("narrative", 1)]:
    idx = np.flatnonzero(AW & GM[g] & (y == lab))
    want |= set(d.id.values[r_.choice(idx, min(4, len(idx)), replace=False)])
with open(OUT / "examples.jsonl", "w") as fo:
    for line in open(ROOT / "data/benchmark_v2/natural_20261116.jsonl"):
        r = json.loads(line)
        if r["id"] in want:
            i_ = int(np.flatnonzero(d.id.values == r["id"])[0])
            r["decisions"] = {NAMEALL[c]: (None if np.isnan(PRED[c][i_]) else int(PRED[c][i_])) for c in VER10}
            r["label"] = int(y[i_])
            fo.write(json.dumps(r) + "\n")
print("done", flush=True)

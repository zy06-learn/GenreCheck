
# ================================================================== RQ2 controlled edits E1/E2 (2026-12-13)
# Appended to lines 1-183 of the final RQ1 analysis, which gives the RQ1 targets, folds and selected verifiers.
# Usage (project root):
#   python -u scripts/analyze_rq2_controlled_20261213.py results/rq1_natural_20261203 results/rq2_controlled_20261213
# Sets: E1 = rq2_e1_v3l_20261206, E2 = rq2_e2_v5l_20261206 (the two final sets share the same 2,447 base items).
# Scores: each configuration's controlled run, plus the earlier run named in reuse.jsonl for items whose verifier
# input is identical to an item scored before. Latency per item: amortized seconds per attempt of the batch that
# scored it. Decisions: each base item's RQ1 fold threshold (fit on the natural targets of the other folds), so the
# unedited condition reproduces the RQ1 decisions. Contrasts are paired on items scored in both conditions;
# intervals: bootstrap over the source clusters of the base items (B = 1000).
# Outputs: items.csv, values.csv, contrasts.csv, failures.csv
import ast
ROOT = TAB.parent.parent
LOC9 = [c for c, _ in VER if c not in API]
NAME = dict(VER)
SETS = {"E1": "rq2_e1_v3l_20261206", "E2": "rq2_e2_v5l_20261206"}
ID2I = {v: i for i, v in enumerate(d.id.values)}

# thresholds per fold (RQ1 OOF rule)
THR = {}
for c in LOC9:
    sv = d[c].values.astype(float)
    ok = ~np.isnan(sv)
    THR[c] = [best_threshold(sv[ok & (fold != k)], y[ok & (fold != k)]) for k in range(K)]


def load_run(run):
    sc, lat = {}, {}
    for line in open(ROOT / run / "scores.jsonl"):
        r = json.loads(line)
        sc[r["id"]] = r["score"]
    for line in open(ROOT / run / "cost.jsonl"):
        r = json.loads(line)
        for sid in r["sample_ids"]:
            lat[sid] = 1000 * r["amortized_s_per_attempt"]
    return sc, lat


RUNS = {}


def run(runpath):
    if runpath not in RUNS:
        RUNS[runpath] = load_run(runpath)
    return RUNS[runpath]


items = []
for E, stem in SETS.items():
    for line in open(ROOT / f"data/benchmark_v2/{stem}.jsonl"):
        r = json.loads(line)
        meta = r[E.lower()] if isinstance(r[E.lower()], dict) else ast.literal_eval(r[E.lower()])
        cond = (f"{meta['level']}-{meta['position']}" if E == "E1" else meta["condition"])
        items.append({"E": E, "id": r["id"], "base_id": meta["base_id"], "cond": cond, "genre": r["genre"],
                      "faithful": int(r["faithful"]), "src_tokens": r["ref_tokens"]["sources"],
                      "n_places": meta.get("n_places"), "move_unit": meta.get("move_unit")})
it = pd.DataFrame(items)
it["bi"] = it.base_id.map(ID2I)
print("items", len(it), "base not in analysis set:", int(it.bi.isna().sum()), flush=True)
it = it[it.bi.notna()].reset_index(drop=True)
it["bi"] = it.bi.astype(int)
assert (it.faithful.values == y[it.bi.values]).all()
for c in LOC9:
    for E, stem in SETS.items():
        own_sc, own_lat = run(f"results/rq2_controlled_runs_20261206/{c}/{stem}")
        reuse = {}
        for line in open(ROOT / f"results/rq2_verifier_need_20261206/{stem}/{c}/reuse.jsonl"):
            r = json.loads(line)
            reuse[r["id"]] = (r["from_run"], r["from_id"])
        m = (it.E == E).values
        scv, latv = [], []
        for iid in it.id.values[m]:
            if iid in reuse:
                rs, rl = run(reuse[iid][0]); key = reuse[iid][1]
            else:
                rs, rl, key = own_sc, own_lat, iid
            v = rs.get(key)
            scv.append(np.nan if v is None else float(v)); latv.append(rl.get(key, np.nan))
        it.loc[m, f"s:{c}"] = scv
        it.loc[m, f"lat:{c}"] = latv
    print("loaded", c, flush=True)
fold_i = fold[it.bi.values]
for c in LOC9:
    sv = it[f"s:{c}"].values
    thr = np.array(THR[c])[fold_i]
    it[f"p:{c}"] = np.where(np.isnan(sv), np.nan, (sv >= thr).astype(float))
it.drop(columns=[]).to_csv(OUT / "items.csv", index=False)

# failures per condition
fr = []
for (E, cond), g in it.groupby(["E", "cond"]):
    for c in LOC9:
        fr.append({"E": E, "cond": cond, "config": c, "verifier": NAME[c], "items": len(g),
                   "failed": int(g[f"s:{c}"].isna().sum())})
pd.DataFrame(fr).to_csv(OUT / "failures.csv", index=False)

# bootstrap over source clusters of the base items
rng2 = np.random.default_rng(SEED)
bcl = d.source_cluster_id.astype("category").cat.codes.values


def wauc(s, yy, w):
    o = np.argsort(s, kind="mergesort")
    s, yy, w = s[o], yy[o], w[:, o]
    st = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    wn = np.add.reduceat(w * (yy == 0), st, axis=1)
    wp = np.add.reduceat(w * (yy == 1), st, axis=1)
    below = np.cumsum(wn, 1) - wn
    return (wp * (below + 0.5 * wn)).sum(1) / (wp.sum(1) * wn.sum(1))


def qual(sv, pv, lv, yy, w):
    """rows of w: weights (first row = point). returns dict metric -> array"""
    tpr = (w * ((pv == 1) & (yy == 1))).sum(1) / (w * (yy == 1)).sum(1)
    tnr = (w * ((pv == 0) & (yy == 0))).sum(1) / (w * (yy == 0)).sum(1)
    return {"auroc": 100 * wauc(sv, yy, w), "bacc": 50 * (tpr + tnr), "fnr": 100 * (1 - tpr),
            "fpr": 100 * (1 - tnr), "lat": (w * lv).sum(1) / w.sum(1)}


CONTRASTS = {"E1": [(f"{L}-start", "orig-start") for L in [1024, 2048, 4096, 8192]] +
                   [("4096-middle", "4096-start"), ("4096-end", "4096-start")],
             "E2": [("d_orig", "orig"), ("d_gathered", "d_orig"), ("d_spread", "d_orig"), ("d_control", "d_orig"),
                    ("d_spread", "d_control"), ("d_spread", "d_gathered")]}
vrows, crows = [], []
for E in SETS:
    e = it[it.E == E]
    piv = {cond: g.set_index("base_id") for cond, g in e.groupby("cond")}
    for genre in ["all"] + GENRES:
        for c in LOC9:
            for cond, g in piv.items():
                g = g if genre == "all" else g[g.genre == genre]
                ok = g[f"s:{c}"].notna().values
                if ok.sum() < 20 or len(set(g.faithful.values[ok])) < 2:
                    continue
                q = qual(g[f"s:{c}"].values[ok], g[f"p:{c}"].values[ok], g[f"lat:{c}"].values[ok],
                         g.faithful.values[ok], np.ones((1, ok.sum())))
                vrows.append({"E": E, "cond": cond, "genre": genre, "config": c, "verifier": NAME[c],
                              "n": int(ok.sum()), "src_tokens": float(g.src_tokens.values[ok].mean()),
                              **{k: float(v[0]) for k, v in q.items()}})
            for a, b in CONTRASTS[E]:
                if a not in piv or b not in piv:
                    continue
                ga, gb = piv[a], piv[b]
                if genre != "all":
                    ga, gb = ga[ga.genre == genre], gb[gb.genre == genre]
                common = ga.index.intersection(gb.index)
                ga, gb = ga.loc[common], gb.loc[common]
                ok = (ga[f"s:{c}"].notna() & gb[f"s:{c}"].notna()).values
                ga, gb = ga[ok], gb[ok]
                yy = ga.faithful.values
                if len(ga) < 20 or (yy == 1).sum() < 5 or (yy == 0).sum() < 5:
                    continue
                cl_ = bcl[ga.bi.values]
                u, inv = np.unique(cl_, return_inverse=True)
                draws = np.stack([np.bincount(rng2.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(B)])
                w = np.concatenate([np.ones((1, len(u))), draws])[:, inv].astype(np.float32)
                qa = qual(ga[f"s:{c}"].values, ga[f"p:{c}"].values, ga[f"lat:{c}"].values, yy, w)
                qb = qual(gb[f"s:{c}"].values, gb[f"p:{c}"].values, gb[f"lat:{c}"].values, yy, w)
                row = {"E": E, "a": a, "b": b, "genre": genre, "config": c, "verifier": NAME[c], "n": len(ga),
                       "n_unsupported": int((yy == 0).sum()),
                       "tok_a": float(ga.src_tokens.mean()), "tok_b": float(gb.src_tokens.mean())}
                for k in qa:
                    dd = qa[k] - qb[k]
                    row.update({f"{k}_a": float(qa[k][0]), f"{k}_b": float(qb[k][0]), f"{k}_d": float(dd[0]),
                                f"{k}_lo": ci(dd[1:])[0], f"{k}_hi": ci(dd[1:])[1], f"{k}_sig": sig(dd[1:])})
                crows.append(row)
        print(E, genre, flush=True)
pd.DataFrame(vrows).to_csv(OUT / "values.csv", index=False)
pd.DataFrame(crows).to_csv(OUT / "contrasts.csv", index=False)
print("done ->", OUT, flush=True)

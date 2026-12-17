
# ================================================================== v16 (2026-12-11) additions
# Compute return on the natural distribution (user, 2026-12-11: efficiency = how quality changes when compute doubles,
# e.g. model parameters or time; no composite metric). For each ladder of one method, quality (x100) is regressed on
# log2 compute across its configurations, on all genres and on each genre (natural, no length control); the slope is
# the gain per doubling. A genre's return is compared with the all-genre return by the bootstrap over sources.
# Parameter axis: parameter counts as listed in the configuration table of the method doc. Time axis: latency per target in the same setting; a
# ladder whose latency span in a setting is under 1.5x gets no time slope there (no extra compute spent).
PARAMS = {"judge-qwen3.5-2b-aggrefact": 2e9, "judge-qwen3.5-4b-aggrefact": 4e9, "judge-qwen3.5-9b-aggrefact": 9e9,
          "alignscore-base": 164e6, "alignscore-large": 408e6,
          "minicheck-rbta": 355e6, "minicheck-dbta": 435e6, "minicheck-ft5": 783e6, "minicheck-bespoke7b": 7e9}
PLAD = {"Qwen3.5 (2B, 4B, 9B)": ["judge-qwen3.5-2b-aggrefact", "judge-qwen3.5-4b-aggrefact", "judge-qwen3.5-9b-aggrefact"],
        "AlignScore (base, large)": ["alignscore-base", "alignscore-large"],
        "MiniCheck (RoBERTa to 7B)": ["minicheck-rbta", "minicheck-dbta", "minicheck-ft5", "minicheck-bespoke7b"]}
TLAD = {**PLAD, "FactCC (whole, chunked)": ["factcc-official", "factcc-chunked"],
        "HHEM (1.0, 2.1)": ["hhem-1.0-open", "hhem-2.1-open"]}
ST16 = ["all"] + GENRES
for c in sorted({c for lad in TLAD.values() for c in lad} | set(LOC)):
    if True:
        s = d[c].values.astype(float)
        ok = ~np.isnan(s)
        pred = np.where(ok, (s >= 0.5).astype(float), np.nan) if info[c]["binary"] else oof_decisions(s, ok)
        for g in GENRES:
            Q[c][("gen", g)] = metrics_on(c, s, ok, pred, GM[g])
qv = lambda c, st, m: Q[c]["all"][m] if st == "all" else Q[c][("gen", st)][m]
lt = lambda c, st: latency(c) if st == "all" else latency(c, [st])


def slope_rows(kind, name, cs, xfun):
    out = []
    base = {}
    for st in ST16:
        x = xfun(cs, st)
        span = float(2 ** (x.max() - x.min()))
        for m in ["auroc", "bacc"]:
            qp = 100 * np.array([qv(c, st, m)[0] for c in cs]); qb = 100 * np.stack([qv(c, st, m)[1] for c in cs], 1)
            ok_ = kind == "params" or span >= 1.5
            sp = float(ols(x, qp)) if ok_ else np.nan
            sb = ols(x, qb) if ok_ else None
            r = {"axis": kind, "ladder": name, "setting": st, "metric": m, "span": span,
                 "slope": sp, "lo": ci(sb)[0] if ok_ else np.nan, "hi": ci(sb)[1] if ok_ else np.nan,
                 "quality_low": qp[0], "quality_high": qp[-1],
                 "latency_low_ms": lt(cs[0], st), "latency_high_ms": lt(cs[-1], st)}
            if st == "all":
                base[m] = (sp, sb)
            elif ok_ and base[m][1] is not None:
                db = sb - base[m][1]
                r.update({"d": sp - base[m][0], "d_lo": ci(db)[0], "d_hi": ci(db)[1], "d_sig": sig(db)})
            out.append(r)
    return out


rows16 = []
for name, cs in PLAD.items():
    rows16 += slope_rows("params", name, cs, lambda cs, st: np.log2(np.array([PARAMS[c] for c in cs])))
for name, cs in TLAD.items():
    rows16 += slope_rows("time", name, cs, lambda cs, st: np.log2(np.array([lt(c, st) for c in cs])))
rows16 += slope_rows("time", "Across methods (9 local)", LOC, lambda cs, st: np.log2(np.array([lt(c, st) for c in cs])))
pd.DataFrame(rows16).to_csv(OUT / "compute_return_natural.csv", index=False)
print("v16 additions written", flush=True)
vals16 = []
for c in sorted({c for lad in TLAD.values() for c in lad} | set(LOC)):
    for st in ST16:
        r = {"config": c, "verifier": NAMEALL[c], "setting": st, "params": PARAMS.get(c), "latency_ms": lt(c, st)}
        for m in QM:
            if m in Q[c]["all"]:
                r[m] = 100 * qv(c, st, m)[0]
        vals16.append(r)
pd.DataFrame(vals16).to_csv(OUT / "compute_return_values.csv", index=False)
print("v16 values written", flush=True)


# ================================================================== v12 (2026-12-11) additions
# Result 2 genre table (AUROC, BAcc, FNR, FPR, time per 1K tokens), Result 3 tasks at <=512 tokens with latency,
# Result 4 ranking table with latency, Result 5 compute return (slopes, frontier, budget selection, method ladders).
# Qwen3.5-0.8B is excluded from every v12 pool: 12% of its replies run >= 500 tokens and 11.7% are unparsed, so its
# latency reflects runaway generation (checked 2026-12-11).
NAMEALL = dict(NAMES)
QM = ["auroc", "bacc", "fnr", "fpr"]
EXCL = {"judge-qwen3.5-0.8b-aggrefact"}
POOL = [c for f, cs in FAMILY.items() for c in cs if c in info and c not in API and c not in EXCL]
dfull = pd.read_csv(TAB / "targets.csv")
TOK = dfull.groupby(["genre", "src_bin"]).src_tokens.mean().to_dict()

Q = {}  # c -> key -> {m: (point, boot)} ; keys: "all", ("cell", g, b), ("tb", task)


def metrics_on(c, s, ok, pred, m):
    tpr, tnr, tpr_b, tnr_b = rates(pred, m)
    out = {"bacc": ((tpr + tnr) / 2, (tpr_b + tnr_b) / 2), "fnr": (1 - tpr, 1 - tpr_b), "fpr": (1 - tnr, 1 - tnr_b),
           "cov": float(ok[m].mean())}
    if not info[c]["binary"]:
        a, ab = auroc(s, m)
        out["auroc"] = (a, ab)
    return out


TB = {"summ": SUMM & (d.src_bin == "<=512").values, "qa": TM["qa"] & (d.src_bin == "<=512").values}
for c in POOL + ["judge-claude-sonnet-5.5-conf"]:
    s = d[c].values.astype(float)
    ok = ~np.isnan(s)
    pred = np.where(ok, (s >= 0.5).astype(float), np.nan) if info[c]["binary"] else oof_decisions(s, ok)
    Q[c] = {"all": metrics_on(c, s, ok, pred, ALL)}
    for (g, b) in ELIG:
        Q[c][("cell", g, b)] = metrics_on(c, s, ok, pred, CELL[(g, b)])
    for t, m in TB.items():
        Q[c][("tb", t)] = metrics_on(c, s, ok, pred, m)
    print("v12 pool", NAMEALL[c], flush=True)


def lat_cell(c, g, b):
    return None if c in API else latency(c, [g], [b])


def eq(c, g, m):
    """equal-length genre value and rest value (point, boot), as in length_gaps; m may be 'loglat'"""
    cells = [k for k in COMP if k[0] == g]
    gv, rv, gb, rb = [], [], [], []
    for (gg, bb) in cells:
        others = [k for k in ELIG if k[1] == bb and k[0] != gg]
        if m == "loglat":
            gv.append(np.log2(lat_cell(c, gg, bb)))
            rv.append(np.mean([np.log2(lat_cell(c, *k)) for k in others]))
        else:
            gv.append(Q[c][("cell", gg, bb)][m][0]); gb.append(Q[c][("cell", gg, bb)][m][1])
            rv.append(np.mean([Q[c][("cell",) + k][m][0] for k in others]))
            rb.append(np.mean([Q[c][("cell",) + k][m][1] for k in others], 0))
    if m == "loglat":
        return float(np.mean(gv)), None, float(np.mean(rv)), None
    return float(np.mean(gv)), np.mean(gb, 0), float(np.mean(rv)), np.mean(rb, 0)


def setting_q(c, st, m):
    """(point, boot) quality and log2 latency for a setting: 'all' or genre (genre side) or 'rest:g'"""
    if st == "all":
        if m == "loglat":
            return float(np.log2(latency(c))), None
        return Q[c]["all"][m]
    g = st.split(":")[-1]
    pg, bg, pr, br = eq(c, g, m)
    return (pg, bg) if not st.startswith("rest:") else (pr, br)


def ols(x, Y):
    """slope of Y (n_cfg or B x n_cfg) on x"""
    xc = x - x.mean()
    return (Y - Y.mean(-1, keepdims=True)) @ xc / (xc @ xc)


def rankcorr(x, Y):
    rx = np.argsort(np.argsort(x)).astype(float)
    Yr = np.argsort(np.argsort(Y, -1), -1).astype(float)
    rx = rx - rx.mean(); Yr = Yr - Yr.mean(-1, keepdims=True)
    return (Yr @ rx) / np.sqrt((Yr ** 2).sum(-1) * (rx @ rx))


def frontier(cfgs, x, q, higher=True):
    o = np.argsort(x); best = -np.inf; f = []
    for i in o:
        v = q[i] if higher else -q[i]
        if v > best:
            f.append(cfgs[i]); best = v
    return f


SETTINGS5 = ["all"] + GENRES
LOCX = [c for c in LOC]                       # 9 selected local verifiers
LOCX_NR = [c for c in LOCX if c != "lex-rougeL-p"]
rows, frows = [], []
for setname, cfgs in [("cross_method", LOCX), ("cross_method_no_rougeL", LOCX_NR)]:
    for st in SETTINGS5:
        x = np.array([setting_q(c, st, "loglat")[0] for c in cfgs])
        xr = None if st == "all" else np.array([setting_q(c, "rest:" + st, "loglat")[0] for c in cfgs])
        for m in QM:
            qp = 100 * np.array([setting_q(c, st, m)[0] for c in cfgs])
            qb = 100 * np.stack([setting_q(c, st, m)[1] for c in cfgs], 1)
            sp, sbt = float(ols(x, qp)), ols(x, qb)
            rp, rbt = float(rankcorr(x, qp)), rankcorr(x, qb)
            row = {"pool": setname, "setting": st, "metric": m, "n_cfg": len(cfgs), "slope": sp,
                   "slope_lo": ci(sbt)[0], "slope_hi": ci(sbt)[1], "spearman": rp,
                   "spearman_lo": ci(rbt)[0], "spearman_hi": ci(rbt)[1]}
            if st != "all":
                qrp = 100 * np.array([setting_q(c, "rest:" + st, m)[0] for c in cfgs])
                qrb = 100 * np.stack([setting_q(c, "rest:" + st, m)[1] for c in cfgs], 1)
                srp, srb = float(ols(xr, qrp)), ols(xr, qrb)
                row.update({"slope_rest": srp, "d_slope": sp - srp, "d_slope_lo": ci(sbt - srb)[0],
                            "d_slope_hi": ci(sbt - srb)[1], "d_slope_sig": sig(sbt - srb)})
            if setname == "cross_method":
                fr = frontier(cfgs, x, qp, higher=(m in ("auroc", "bacc")))
                idx = [cfgs.index(c) for c in fr]
                if len(idx) >= 2:
                    fs, fsb = float(ols(x[idx], qp[idx])), ols(x[idx], qb[:, idx])
                    row.update({"frontier_slope": fs, "frontier_slope_lo": ci(fsb)[0], "frontier_slope_hi": ci(fsb)[1]})
                frows.append({"setting": st, "metric": m, "frontier": " > ".join(NAMEALL[c] for c in fr),
                              "frontier_latency_ms": " > ".join(f"{2 ** x[cfgs.index(c)]:.0f}" for c in fr)})
            rows.append(row)
pd.DataFrame(rows).to_csv(OUT / "compute_return_slopes.csv", index=False)
pd.DataFrame(frows).to_csv(OUT / "compute_return_frontier.csv", index=False)

# method ladders: within a method, from its cheapest to its most expensive configuration
lrows2, vrows = [], []
for f, cs in FAMILY.items():
    cs = [c for c in cs if c in POOL]
    for c in cs:
        for st in SETTINGS5:
            r = {"family": f, "config": c, "verifier": NAMEALL[c], "setting": st,
                 "latency_ms": float(2 ** setting_q(c, st, "loglat")[0]),
                 "coverage": Q[c]["all"]["cov"]}
            for m in QM:
                r[m] = 100 * setting_q(c, st, m)[0]
            vrows.append(r)
    if len(cs) < 2:
        continue
    for st in SETTINGS5:
        x = np.array([setting_q(c, st, "loglat")[0] for c in cs])
        for m in QM:
            qp = 100 * np.array([setting_q(c, st, m)[0] for c in cs])
            qb = 100 * np.stack([setting_q(c, st, m)[1] for c in cs], 1)
            sp, sbt = float(ols(x, qp)), ols(x, qb)
            row = {"family": f, "configs": " < ".join(NAMEALL[c] for c in sorted(cs, key=lambda c: latency(c))),
                   "setting": st, "metric": m, "slope_per_doubling": sp, "lo": ci(sbt)[0], "hi": ci(sbt)[1]}
            if st != "all":
                xr = np.array([setting_q(c, "rest:" + st, "loglat")[0] for c in cs])
                qrp = 100 * np.array([setting_q(c, "rest:" + st, m)[0] for c in cs])
                qrb = 100 * np.stack([setting_q(c, "rest:" + st, m)[1] for c in cs], 1)
                srp, srb = float(ols(xr, qrp)), ols(xr, qrb)
                row.update({"slope_rest": srp, "d_slope": sp - srp, "d_lo": ci(sbt - srb)[0], "d_hi": ci(sbt - srb)[1],
                            "d_sig": sig(sbt - srb)})
            if f == "Qwen judge":
                params = np.log2(np.array([{"judge-qwen3.5-2b-aggrefact": 2, "judge-qwen3.5-4b-aggrefact": 4,
                                            "judge-qwen3.5-9b-aggrefact": 9}[c] for c in cs], float))
                ps, psb = float(ols(params, qp)), ols(params, qb)
                row.update({"slope_per_param_doubling": ps, "param_lo": ci(psb)[0], "param_hi": ci(psb)[1]})
            lrows2.append(row)
pd.DataFrame(lrows2).to_csv(OUT / "ladder_slopes.csv", index=False)
pd.DataFrame(vrows).to_csv(OUT / "ladder_values.csv", index=False)

# budget selection: choose on the whole benchmark among configurations whose overall latency fits the budget
brows = []
for budget in [100, 500, 1500, None]:
    allowed = [c for c in POOL if budget is None or latency(c) <= budget]
    for m in ["bacc", "auroc"]:
        chosen = max(allowed, key=lambda c: Q[c]["all"][m][0])
        for g in GENRES:
            if not [k for k in COMP if k[0] == g]:
                continue
            vals = {c: eq(c, g, m) for c in allowed}
            best = max(allowed, key=lambda c: vals[c][0])
            loss_b = 100 * (vals[best][1] - vals[chosen][1])
            lo, hi = ci(loss_b)
            brows.append({"budget_ms": budget if budget else "none", "metric": m, "n_allowed": len(allowed),
                          "chosen_on_all": NAMEALL[chosen], "genre": g, "best_in_genre": NAMEALL[best],
                          "best_latency_ms_in_genre": float(np.mean([lat_cell(best, *k) for k in COMP if k[0] == g])),
                          "chosen_latency_ms_in_genre": float(np.mean([lat_cell(chosen, *k) for k in COMP if k[0] == g])),
                          "loss": 100 * (vals[best][0] - vals[chosen][0]), "loss_lo": lo, "loss_hi": hi,
                          "transfers": bool(hi < 2.0)})
pd.DataFrame(brows).to_csv(OUT / "budget_selection.csv", index=False)

# Result 2: genre table at equal length (median over the RQ1 verifiers) and time per 1K source tokens
grows = []
for g in GENRES:
    x = lgaps[(lgaps.genre == g) & (lgaps.cells > 0)]
    if not len(x):
        continue
    cells = [k for k in COMP if k[0] == g]
    row = {"genre": g, "bins": " ".join(k[1] for k in cells), "targets": int(sum(CELL[k].sum() for k in cells))}
    for m in QM:
        xm = x[x[m].notna()]
        worse = (xm["d_" + m] < 0) if m in ("auroc", "bacc") else (xm["d_" + m] > 0)
        better = ~worse & (xm["d_" + m] != 0)
        sg = xm["d_" + m + "_sig"].astype(bool)
        row.update({m: 100 * float(xm[m].median()), "d_" + m: 100 * float(xm["d_" + m].median()),
                    m + "_worse": int((worse & sg).sum()), m + "_better": int((better & sg).sum()), m + "_n": len(xm)})
    per, raw = [], []
    for c in LOC:
        lp, lr = [], []
        for (gg, bb) in cells:
            others = [k for k in ELIG if k[1] == bb and k[0] != gg]
            pk = lambda k: lat_cell(c, *k) / TOK[k] * 1000
            lp.append(np.log(pk((gg, bb))) - np.mean([np.log(pk(k)) for k in others]))
            lr.append(np.log(lat_cell(c, gg, bb)) - np.mean([np.log(lat_cell(c, *k)) for k in others]))
        per.append(np.exp(np.mean(lp))); raw.append(np.exp(np.mean(lr)))
    row.update({"time_per_ktok_ratio_median": float(np.median(per)), "time_per_ktok_ratio_min": float(np.min(per)),
                "time_per_ktok_ratio_max": float(np.max(per)), "time_per_target_ratio_median": float(np.median(raw)),
                "mean_tokens_ratio": float(np.exp(np.mean([np.log(TOK[k]) - np.mean([np.log(TOK[o]) for o in ELIG if o[1] == k[1] and o[0] != k[0]]) for k in cells])))})
    grows.append(row)
pd.DataFrame(grows).to_csv(OUT / "genre_table.csv", index=False)
tper = []
for c in LOC:
    for g in GENRES:
        cells = [k for k in COMP if k[0] == g]
        if not cells:
            continue
        lp = []
        for (gg, bb) in cells:
            others = [k for k in ELIG if k[1] == bb and k[0] != gg]
            pk = lambda k: lat_cell(c, *k) / TOK[k] * 1000
            lp.append(np.log(pk((gg, bb))) - np.mean([np.log(pk(k)) for k in others]))
        tper.append({"verifier": NAMEALL[c], "genre": g, "time_per_ktok_ratio": float(np.exp(np.mean(lp)))})
pd.DataFrame(tper).to_csv(OUT / "time_per_ktok_by_verifier.csv", index=False)

# Result 3: tasks at <=512 tokens (equal length) with latency
print("tasks by genre:", d.groupby(["genre", "task"]).size().to_dict(), flush=True)
trows = []
for c, name in VER:
    row = {"config": c, "verifier": name}
    for t in ["summ", "qa"]:
        r = Q[c][("tb", t)]
        row[t + "_n"] = int(TB[t].sum())
        for m in QM:
            if m in r:
                row[f"{t}_{m}"] = 100 * r[m][0]
                row[f"{t}_{m}_lo"], row[f"{t}_{m}_hi"] = [100 * v for v in ci(r[m][1])]
        if c not in API:
            lt = latency_mask(c, TB[t])
            row[t + "_lat_ms"] = lt
            row[t + "_lat_per_ktok"] = lt / d.src_tokens.values[TB[t]].mean() * 1000
    for m in QM:
        if m in Q[c][("tb", "summ")]:
            dd = 100 * (Q[c][("tb", "qa")][m][1] - Q[c][("tb", "summ")][m][1])
            row["d_" + m] = row[f"qa_{m}"] - row[f"summ_{m}"]
            row["d_" + m + "_lo"], row["d_" + m + "_hi"] = ci(dd)
            row["d_" + m + "_sig"] = sig(dd)
    trows.append(row)
pd.DataFrame(trows).to_csv(OUT / "task_equal_length.csv", index=False)

# Result 4: ranking table with latency of the first verifier
rk = rank[rank.metric.isin(["auroc", "bacc"]) & rank.setting.str.startswith("length:")].copy()
inv = {v: k for k, v in NAME.items()}
for col in ["setting_top", "natural_top"]:
    rk[col + "_latency_ms"] = [None if inv[r[col]] in API else
                               float(lgaps[(lgaps.config == inv[r[col]]) & (lgaps.genre == r.setting.split(":")[1])].lat.iloc[0])
                               for _, r in rk.iterrows()]
rk.to_csv(OUT / "rank_table.csv", index=False)
print("v12 additions written", flush=True)

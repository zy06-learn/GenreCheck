
# ================================================================== v13 (2026-12-11) additions
# Gaps at equal length against the mixed benchmark (user, 2026-12-11): for a genre g and each of its comparable
# length bins b, the reference is the whole benchmark (all genres, g included, natural mixture) restricted to bin b;
# g's value and the reference are each averaged over g's bins with equal weight, and the gap is their difference.
# Also written: reference without g ("mixx") and the plain overall value ("nat"), for comparison.
NCELL = dfull[dfull.noncheckable == 0].groupby(["genre", "src_bin"]).size().to_dict()
for c, _ in VER:
    s = d[c].values.astype(float)
    ok = ~np.isnan(s)
    pred = np.where(ok, (s >= 0.5).astype(float), np.nan) if info[c]["binary"] else oof_decisions(s, ok)
    for b in BINS:
        bm = (d.src_bin == b).values
        Q[c][("bin", b)] = metrics_on(c, s, ok, pred, bm)
        for g in GENRES:
            if any(k == (g, b) for k in COMP):
                Q[c][("binx", g, b)] = metrics_on(c, s, ok, pred, bm & ~GM[g])
    print("v13 bins", NAME[c], flush=True)


def per_ktok(c, k):
    lt = lat_cell(c, *k)
    return None if lt is None else lt / TOK[k] * 1000


def mixed_per_ktok(c, b, excl=None):
    """time per 1K source tokens over all genre cells in bin b, weighted by targets (ms)"""
    num = den = 0.0
    for g in GENRES:
        if g == excl or (g, b) not in TOK or not NCELL.get((g, b)):
            continue
        lt = lat_cell(c, g, b)
        if lt is None:
            continue
        num += lt * NCELL[(g, b)]; den += TOK[(g, b)] * NCELL[(g, b)]
    return num / den * 1000


rows = []
for c, name in VER:
    for g in GENRES:
        cells = [k for k in COMP if k[0] == g]
        if not cells:
            continue
        row = {"config": c, "verifier": name, "genre": g, "bins": " ".join(k[1] for k in cells),
               "targets": int(sum(CELL[k].sum() for k in cells))}
        for m in QM:
            if m not in Q[c]["all"]:
                continue
            gp = np.mean([Q[c][("cell",) + k][m][0] for k in cells]); gb = np.mean([Q[c][("cell",) + k][m][1] for k in cells], 0)
            mp = np.mean([Q[c][("bin", k[1])][m][0] for k in cells]); mb_ = np.mean([Q[c][("bin", k[1])][m][1] for k in cells], 0)
            xp = np.mean([Q[c][("binx", g, k[1])][m][0] for k in cells]); xb = np.mean([Q[c][("binx", g, k[1])][m][1] for k in cells], 0)
            nat = Q[c]["all"][m]
            row.update({m: 100 * gp, m + "_mix": 100 * mp, "d_" + m: 100 * (gp - mp),
                        "d_" + m + "_lo": 100 * ci(gb - mb_)[0], "d_" + m + "_hi": 100 * ci(gb - mb_)[1],
                        "d_" + m + "_sig": sig(gb - mb_),
                        m + "_mixx": 100 * xp, "dx_" + m: 100 * (gp - xp), "dx_" + m + "_sig": sig(gb - xb),
                        m + "_nat": 100 * nat[0], "dn_" + m: 100 * (gp - nat[0]), "dn_" + m + "_sig": sig(gb - nat[1])})
        if c not in API:
            row["lat_ms"] = float(np.mean([lat_cell(c, *k) for k in cells]))
            row["ktok_ms"] = float(np.exp(np.mean([np.log(per_ktok(c, k)) for k in cells])))
            row["ktok_ms_mix"] = float(np.exp(np.mean([np.log(mixed_per_ktok(c, k[1])) for k in cells])))
            row["time_ratio"] = row["ktok_ms"] / row["ktok_ms_mix"]
            row["time_ratio_x"] = row["ktok_ms"] / float(np.exp(np.mean([np.log(mixed_per_ktok(c, k[1], g)) for k in cells])))
        rows.append(row)
mixgap = pd.DataFrame(rows)
mixgap.to_csv(OUT / "mixed_gaps.csv", index=False)

srows = []
for g in GENRES:
    x = mixgap[mixgap.genre == g]
    if not len(x):
        continue
    row = {"genre": g, "bins": x.bins.iloc[0], "targets": int(x.targets.iloc[0]),
           "share_of_mixed": float(np.mean([CELL[k].sum() / (d.src_bin == k[1]).sum() for k in COMP if k[0] == g]))}
    for m in QM:
        xm = x[x["d_" + m].notna()]
        up = (xm["d_" + m] > 0) & xm["d_" + m + "_sig"]; dn = (xm["d_" + m] < 0) & xm["d_" + m + "_sig"]
        row[m + "_up"], row[m + "_down"], row[m + "_n"] = int(up.sum()), int(dn.sum()), len(xm)
    xl = x[x.time_ratio.notna()]
    row.update({"time_ratio_median": float(xl.time_ratio.median()), "time_ratio_min": float(xl.time_ratio.min()),
                "time_ratio_max": float(xl.time_ratio.max())})
    srows.append(row)
pd.DataFrame(srows).to_csv(OUT / "mixed_genre_summary.csv", index=False)
crow = []
for (g, b) in ELIG:
    crow.append({"genre": g, "bin": b, "n": int(CELL[(g, b)].sum()), "unsupported": int((y[CELL[(g, b)]] == 0).sum()),
                 "comparable": (g, b) in COMP, "bin_total": int((d.src_bin == b).sum())})
pd.DataFrame(crow).to_csv(OUT / "cells_design.csv", index=False)
print("v13 additions written", flush=True)

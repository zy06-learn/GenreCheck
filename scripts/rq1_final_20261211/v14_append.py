
# ================================================================== v14 (2026-12-11) additions
# Length-matched comparison (user, 2026-12-11: report raw values, genre against the mixed benchmark):
# a genre's value and the mixed benchmark's value are both weighted over the genre's length bins by the genre's own
# number of targets in each bin, so the reference is the mixed benchmark with the genre's length distribution.
# Per genre: mean shift over verifiers, slope and intercept of genre value on mixed value across verifiers,
# Kendall tau between the two orderings and significant reversals, each with a bootstrap over sources.
from scipy.stats import kendalltau as _ktau

VER10 = [c for c, _ in VER]
W14 = {g: {k[1]: CELL[k].sum() for k in COMP if k[0] == g} for g in GENRES}
W14 = {g: {b: n / sum(w.values()) for b, n in w.items()} for g, w in W14.items() if w}


def lm(c, g, m):
    """(genre point, genre boot, mixed point, mixed boot) weighted by the genre's targets per bin"""
    w = W14[g]
    gp = sum(w[b] * Q[c][("cell", g, b)][m][0] for b in w); gb = sum(w[b] * Q[c][("cell", g, b)][m][1] for b in w)
    mp = sum(w[b] * Q[c][("bin", b)][m][0] for b in w); mb = sum(w[b] * Q[c][("bin", b)][m][1] for b in w)
    return gp, gb, mp, mb


def mixed_lat(c, b):
    """per-target latency over all genre cells in bin b, weighted by targets (ms)"""
    ks = [(g, b) for g in GENRES if NCELL.get((g, b)) and lat_cell(c, g, b) is not None]
    return sum(lat_cell(c, *k) * NCELL[k] for k in ks) / sum(NCELL[k] for k in ks)


def lm_time(c, g):
    """(genre ms/1K tok, mixed ms/1K tok, genre ms/target, mixed ms/target); geometric mean over bins, genre weights"""
    w = W14[g]
    gm = lambda f: float(np.exp(sum(w[b] * np.log(f(b)) for b in w)))
    return gm(lambda b: per_ktok(c, (g, b))), gm(lambda b: mixed_per_ktok(c, b)), \
        gm(lambda b: lat_cell(c, g, b)), gm(lambda b: mixed_lat(c, b))


rows, srows = [], []
for g in W14:
    for m in QM:
        cs = [c for c in VER10 if m in Q[c]["all"]]
        G_, Gb, M_, Mb = [], [], [], []
        for c in cs:
            gp, gb, mp, mb = lm(c, g, m)
            G_.append(gp); Gb.append(gb); M_.append(mp); Mb.append(mb)
            dd = gb - mb
            r = {"genre": g, "metric": m, "config": c, "verifier": NAME[c], "genre_value": 100 * gp, "mixed_value": 100 * mp,
                 "d": 100 * (gp - mp), "d_lo": 100 * ci(dd)[0], "d_hi": 100 * ci(dd)[1], "d_sig": sig(dd)}
            if m == "auroc" and c not in API:
                gt, mt, gl, ml = lm_time(c, g)
                r.update({"genre_ms_per_ktok": gt, "mixed_ms_per_ktok": mt, "time_ratio": gt / mt,
                          "genre_ms_per_target": gl, "mixed_ms_per_target": ml})
            rows.append(r)
        G_, M_ = 100 * np.array(G_), 100 * np.array(M_)
        Gb, Mb = 100 * np.stack(Gb, 1), 100 * np.stack(Mb, 1)  # B x n
        D_ = Gb - Mb
        xc = Mb - Mb.mean(1, keepdims=True); yc = Gb - Gb.mean(1, keepdims=True)
        sb_ = (xc * yc).sum(1) / (xc ** 2).sum(1)
        sp = float(np.polyfit(M_, G_, 1)[0]); ip = float(np.polyfit(M_, G_, 1)[1])
        tau_b = np.array([_ktau(Mb[i], Gb[i])[0] for i in range(Mb.shape[0])])
        # significant reversals: pair ordered i above j on the mixed benchmark, genre order i above j in <= 2.5% of resamples
        rev = 0; revpairs = []
        for i in range(len(cs)):
            for j in range(len(cs)):
                if M_[i] > M_[j] and (Gb[:, i] > Gb[:, j]).mean() <= 0.025:
                    rev += 1; revpairs.append(f"{NAME[cs[j]]}>{NAME[cs[i]]}")
        top = cs[int(np.argmax(G_))]; top_mix = cs[int(np.argmax(M_))]
        dsig = np.array([sig(D_[:, i]) for i in range(len(cs))]); dpt = G_ - M_
        srows.append({"genre": g, "metric": m, "bins": " ".join(W14[g]), "targets": int(sum(CELL[(g, b)].sum() for b in W14[g])),
                      "share_of_mixed": float(sum(W14[g][b] * CELL[(g, b)].sum() / (d.src_bin == b).sum() for b in W14[g])),
                      "mean_shift": float(dpt.mean()), "mean_shift_lo": ci(D_.mean(1))[0], "mean_shift_hi": ci(D_.mean(1))[1],
                      "mean_shift_sig": sig(D_.mean(1)),
                      "slope": sp, "slope_lo": ci(sb_)[0], "slope_hi": ci(sb_)[1], "intercept": ip,
                      "tau": float(_ktau(M_, G_)[0]), "tau_lo": ci(tau_b)[0], "tau_hi": ci(tau_b)[1],
                      "reversals": rev, "reversed_pairs": "; ".join(revpairs),
                      "n_down": int(((dpt < 0) & dsig).sum()), "n_up": int(((dpt > 0) & dsig).sum()), "n": len(cs),
                      "first_genre": NAME[top], "first_mixed": NAME[top_mix],
                      "first_genre_ms": None if top in API else lm_time(top, g)[2]})
v14 = pd.DataFrame(rows)
v14.to_csv(OUT / "lm_values.csv", index=False)
v14s = pd.DataFrame(srows)
v14s.to_csv(OUT / "lm_summary.csv", index=False)
print("v14 additions written", flush=True)

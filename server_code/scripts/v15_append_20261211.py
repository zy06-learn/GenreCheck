
# ================================================================== v15 (2026-12-11) additions
# Natural distribution only (user, 2026-12-11: RQ1 ignores length; length is RQ2): each genre's value on all its
# targets against the verifier's value on the whole natural distribution (all genres, the genre included).
# Per genre: mean shift over verifiers, slope of genre value on overall value across verifiers, Kendall tau and
# significant reversals, each with the bootstrap over sources; first verifier in the genre with its latency.
rows, srows = [], []
for g in GENRES:
    for m in QM:
        cs = [c for c, _ in VER if m in R[c]["all"]]
        G_, Gb, M_, Mb = [], [], [], []
        for c in cs:
            gp, gb = R[c][f"g:{g}"][m], R[c][f"g:{g}"]["b_" + m]
            mp, mb_ = R[c]["all"][m], R[c]["all"]["b_" + m]
            G_.append(gp); Gb.append(gb); M_.append(mp); Mb.append(mb_)
            dd = gb - mb_
            r = {"genre": g, "metric": m, "config": c, "verifier": NAME[c], "genre_value": 100 * gp, "overall_value": 100 * mp,
                 "d": 100 * (gp - mp), "d_lo": 100 * ci(dd)[0], "d_hi": 100 * ci(dd)[1], "d_sig": sig(dd)}
            if m == "auroc" and c not in API:
                r.update({"genre_ms_per_target": R[c][f"g:{g}"]["lat"], "overall_ms_per_target": R[c]["all"]["lat"],
                          "time_ratio": R[c][f"g:{g}"]["lat"] / R[c]["all"]["lat"]})
            rows.append(r)
        G_, M_ = 100 * np.array(G_), 100 * np.array(M_)
        Gb, Mb = 100 * np.stack(Gb, 1), 100 * np.stack(Mb, 1)
        D_ = Gb - Mb
        xc = Mb - Mb.mean(1, keepdims=True); yc = Gb - Gb.mean(1, keepdims=True)
        sb_ = (xc * yc).sum(1) / (xc ** 2).sum(1)
        sp, ip = (float(v) for v in np.polyfit(M_, G_, 1))
        tau_b = np.array([kendalltau(Mb[i], Gb[i])[0] for i in range(Mb.shape[0])])
        rev = 0; revpairs = []
        for i in range(len(cs)):
            for j in range(len(cs)):
                if M_[i] > M_[j] and (Gb[:, i] > Gb[:, j]).mean() <= 0.025:
                    rev += 1; revpairs.append(f"{NAME[cs[j]]}>{NAME[cs[i]]}")
        dsig = np.array([sig(D_[:, i]) for i in range(len(cs))]); dpt = G_ - M_
        top = cs[int(np.argmax(G_))]
        srows.append({"genre": g, "metric": m, "targets": int(GM[g].sum()), "share_of_overall": float(GM[g].mean()),
                      "mean_shift": float(dpt.mean()), "mean_shift_lo": ci(D_.mean(1))[0], "mean_shift_hi": ci(D_.mean(1))[1],
                      "mean_shift_sig": sig(D_.mean(1)),
                      "slope": sp, "slope_lo": ci(sb_)[0], "slope_hi": ci(sb_)[1], "intercept": ip,
                      "tau": float(kendalltau(M_, G_)[0]), "tau_lo": ci(tau_b)[0], "tau_hi": ci(tau_b)[1],
                      "reversals": rev, "reversed_pairs": "; ".join(revpairs),
                      "n_down": int(((dpt < 0) & dsig).sum()), "n_up": int(((dpt > 0) & dsig).sum()), "n": len(cs),
                      "first_genre": NAME[top], "first_overall": NAME[cs[int(np.argmax(M_))]],
                      "first_genre_ms": None if top in API else R[top][f"g:{g}"]["lat"]})
pd.DataFrame(rows).to_csv(OUT / "nat_values.csv", index=False)
pd.DataFrame(srows).to_csv(OUT / "nat_summary.csv", index=False)
print("v15 additions written", flush=True)

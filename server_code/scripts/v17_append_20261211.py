# ================================================================== v17 (2026-12-11) additions
# Efficiency as the quality-latency Pareto frontier and the gap to it (user, 2026-12-11: "改用前沿+差距").
# In each setting (all genres; each genre, natural distribution) the 9 selected local verifiers are points
# (latency per target in that setting, quality x100). The frontier at latency t is the best quality reached by any
# verifier with latency <= t (non-decreasing step function, no interpolation). A verifier's gap is the frontier at its
# own latency minus its quality: 0 on the frontier, otherwise the points lost against a verifier at most as slow.
# Latency is the measured mean and is held fixed; quality is resampled with the paired source bootstrap, the frontier
# being rebuilt in every resample. A genre's gap is compared with the all-genre gap by the same bootstrap.
def front_gap(q, lat):
    """q: (k,) or (k,B) quality; lat: (k,) latency -> gap with the shape of q"""
    return np.stack([q[lat <= lat[i]].max(0) - q[i] for i in range(len(lat))])


rows17 = []
for m in ["auroc", "bacc"]:
    base = {}
    for st in ST16:
        lat = np.array([lt(c, st) for c in LOC])
        qp = 100 * np.array([qv(c, st, m)[0] for c in LOC]); qb = 100 * np.stack([qv(c, st, m)[1] for c in LOC])
        gp, gb = front_gap(qp, lat), front_gap(qb, lat)
        for i, c in enumerate(LOC):
            r = {"config": c, "verifier": NAMEALL[c], "setting": st, "metric": m, "latency_ms": lat[i],
                 "quality": qp[i], "gap": gp[i], "gap_lo": ci(gb[i])[0], "gap_hi": ci(gb[i])[1],
                 "on_frontier": bool(gp[i] <= 1e-9), "p_frontier": float(np.mean(gb[i] <= 1e-9))}
            if st == "all":
                base[c] = (gp[i], gb[i])
            else:
                db = gb[i] - base[c][1]
                r.update({"d": gp[i] - base[c][0], "d_lo": ci(db)[0], "d_hi": ci(db)[1], "d_sig": sig(db)})
            rows17.append(r)
pd.DataFrame(rows17).to_csv(OUT / "frontier_natural.csv", index=False)
print("v17 frontier written", flush=True)

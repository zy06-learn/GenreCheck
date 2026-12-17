"""Create analyze_rq1_v11 from v10: AUROC joins BAcc as a main quality metric; efficiency split into quality and time."""
from pathlib import Path

src = Path("scripts/analyze_rq1_v10_20261203.py")
dst = Path("scripts/analyze_rq1_v11_20261211.py")
assert not dst.exists()
s = src.read_text()


def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)


rep('"""v10 (2026-12-03):',
    '"""v11 (2026-12-11): AUROC and BAcc are both main quality metrics (user, 2026-12-11); FNR/FPR stay as the error-direction\n'
    'analysis. Rankings are also computed by AUROC (verifiers with continuous scores). A verifier-genre pair fails to transfer\n'
    'when, at equal length, BAcc or AUROC or E is significantly lower, or it falls significantly below a verifier it beats\n'
    'on the natural distribution (by BAcc, AUROC or E). Uniform failure is also computed at equal length (every verifier\n'
    'significantly lower in BAcc or AUROC). New output efficiency_split.csv: log E ratio = quality part + time part, exactly,\n'
    'without length control (genre against all other genres) and at equal length (per cell against the other genres in the\n'
    'bin, averaged over the genre\'s comparable cells). Everything else is unchanged from v10.\n'
    'v10 (2026-12-03):')

rep('for m, cs in [("bacc", [c for c, _ in VER]), ("E", LOC)]:',
    'for m, cs in [("bacc", [c for c, _ in VER]), ("auroc", [c for c, _ in VER if not info[c]["binary"]]), ("E", LOC)]:')

rep('''        e_low = bool(c not in API and x.get("d_E_sig", False) and x.d_E < 0)''',
    '''        auroc_low = bool(pd.notna(x.get("d_auroc")) and x.get("d_auroc_sig", False) and x.d_auroc < 0)
        e_low = bool(c not in API and x.get("d_E_sig", False) and x.d_E < 0)''')
rep('''        status = "transfer" if not (bacc_low or e_low or len(drop)) else "fail"''',
    '''        status = "transfer" if not (bacc_low or auroc_low or e_low or len(drop)) else "fail"''')
rep('''"bacc_lower": bacc_low,
                      "E_lower": e_low,''',
    '''"bacc_lower": bacc_low,
                      "auroc_lower": auroc_low, "E_lower": e_low,''')

rep('''       "uniform_failure_genres": summary[summary.uniform_failure].genre.tolist()}''',
    '''       "uniform_failure_genres": summary[summary.uniform_failure].genre.tolist(),
       "uniform_failure_genres_equal_length": [
           g for g in GENRES
           if len(transfer[(transfer.genre == g) & (transfer.status != "n/a")]) > 0
           and bool((transfer[(transfer.genre == g) & (transfer.status != "n/a")][["bacc_lower", "auroc_lower"]]
                     .any(axis=1)).all())]}''')

s += '''
# ------------------------------------------------------------------ v11: efficiency split (log E ratio = quality + time)
LN2 = np.log(2)
rows = []
raw = pd.read_csv(OUT / "genre_gaps.csv")
for _, r in raw[raw.lat.notna()].iterrows():
    q = LN2 / sb * np.log(r.bacc / r.bacc_rest)
    t = -LN2 / sl * np.log(r.lat / r.lat_rest)
    rows.append({"setting": "no_length_control", "config": r.config, "verifier": r.verifier, "genre": r.genre,
                 "E_ratio": float(np.exp(q + t)), "Q_part": float(np.exp(q)), "T_part": float(np.exp(t)),
                 "check_d_E": float(r.d_E)})
cells = pd.read_csv(OUT / "length_cells.csv")
cells = cells[cells.comparable & cells.lat.notna()]
for (c, v), dv in cells.groupby(["config", "verifier"]):
    acc = {}
    for b, d in dv.groupby("bin"):
        for _, r in d.iterrows():
            o = d[d.genre != r.genre]
            if len(o) == 0:
                continue
            q = LN2 / sb * (np.log(r.bacc) - np.log(o.bacc).mean())
            t = -LN2 / sl * (np.log(r.lat) - np.log(o.lat).mean())
            acc.setdefault(r.genre, []).append((q, t))
    lg = pd.read_csv(OUT / "length_gaps.csv").set_index(["config", "genre"])
    for g, qt in acc.items():
        q, t = np.mean([a for a, _ in qt]), np.mean([b for _, b in qt])
        rows.append({"setting": "equal_length", "config": c, "verifier": v, "genre": g,
                     "E_ratio": float(np.exp(q + t)), "Q_part": float(np.exp(q)), "T_part": float(np.exp(t)),
                     "check_d_E": float(lg.loc[(c, g), "d_E"])})
sp = pd.DataFrame(rows)
assert (sp.E_ratio - sp.check_d_E).abs().max() < 1e-9, "split does not reproduce d_E"
sp.drop(columns="check_d_E").to_csv(OUT / "efficiency_split.csv", index=False)
print("efficiency split written; identity holds")
'''
dst.write_text(s)
print("wrote", dst)

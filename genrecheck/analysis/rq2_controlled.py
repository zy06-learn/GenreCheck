"""RQ2, controlled edits: quality and latency before and after padding, decontextualization and moving. (Table 4)

  python -m genrecheck.analysis.rq2_controlled --tables results/tables --out results/rq2_controlled

Each edited item uses the decision threshold of its original target (fit on the other folds of the natural data), so
the unedited condition repeats the decisions of RQ1. Contrasts are paired on the items scored in both conditions;
intervals come from 1,000 bootstrap resamples of source clusters.

Outputs
  values.csv     every condition, on all genres and in each genre, per verifier
  contrasts.csv  edited minus reference condition, with intervals
  genre_gap.csv  mean BAcc over the local verifiers per genre and condition, and the best genre minus the worst
"""
from pathlib import Path

import numpy as np
import pandas as pd

from genrecheck.analysis.common import B, K, NAMES, SEED, Study, arguments, ci, sig, write
from genrecheck.common import GENRES

# experiment -> (edited condition, reference condition)
CONTRASTS = {
    "padding": [(f"{n}-start", "orig-start") for n in (1024, 2048, 4096, 8192)] +
               [("4096-middle", "4096-start"), ("4096-end", "4096-start")],
    "moving": [("decontextualized", "original"), ("gathered", "decontextualized"), ("spread", "decontextualized"),
               ("control", "decontextualized"), ("spread", "control"), ("spread", "gathered")]}


def load_items(study, tables):
    """one row per edited item, with the score, decision and latency of every local verifier"""
    it = pd.read_csv(Path(tables) / "edited.csv.gz")
    it["base"] = it.base_id.map({v: i for i, v in enumerate(study.d.id.values)})
    it = it[it.base.notna()].reset_index(drop=True)
    it["base"] = it.base.astype(int)
    it["faithful"] = study.y[it.base.values]
    for c in study.local:
        s = it[f"score:{c}"].values
        thr = np.array([study.threshold(c, study.fold != k) for k in range(K)])[study.fold[it.base.values]]
        it[f"pred:{c}"] = np.where(np.isnan(s), np.nan, (s >= thr).astype(float))
    return it


def weighted_auroc(s, y, w):
    o = np.argsort(s, kind="mergesort")
    s, y, w = s[o], y[o], w[:, o]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    wn = np.add.reduceat(w * (y == 0), starts, axis=1)
    wp = np.add.reduceat(w * (y == 1), starts, axis=1)
    below = np.cumsum(wn, 1) - wn
    return (wp * (below + 0.5 * wn)).sum(1) / (wp.sum(1) * wn.sum(1))


def measures(g, c, w):
    """metric -> one value per row of the weights w"""
    y, p = g.faithful.values, g[f"pred:{c}"].values
    tpr = (w * ((p == 1) & (y == 1))).sum(1) / (w * (y == 1)).sum(1)
    tnr = (w * ((p == 0) & (y == 0))).sum(1) / (w * (y == 0)).sum(1)
    return {"bacc": 50 * (tpr + tnr), "auroc": 100 * weighted_auroc(g[f"score:{c}"].values, y, w),
            "fnr": 100 * (1 - tpr), "fpr": 100 * (1 - tnr), "latency_ms": (w * g[f"latency:{c}"].values).sum(1) / w.sum(1)}


def main():
    args = arguments(__doc__)
    study = Study(args.tables)
    cluster = study.cluster
    rng = np.random.default_rng(SEED)
    values, contrasts = [], []
    edited = load_items(study, args.tables)
    for exp in CONTRASTS:
        by_cond = {k: g.set_index("base_id") for k, g in edited[edited.experiment == exp].groupby("condition")}
        for genre in ["all"] + GENRES:
            part = {k: g if genre == "all" else g[g.genre == genre] for k, g in by_cond.items()}
            for c in study.local:
                head = {"experiment": exp, "genre": genre, "config": c, "verifier": NAMES[c]}
                for cond, g in part.items():
                    g = g[g[f"score:{c}"].notna()]
                    if len(g) < 20 or g.faithful.nunique() < 2:
                        continue
                    q = measures(g, c, np.ones((1, len(g))))
                    values.append({**head, "condition": cond, "n": len(g), "src_tokens": g.src_tokens.mean(),
                                   **{k: float(v[0]) for k, v in q.items()}})
                for a, b in CONTRASTS[exp]:
                    common = part[a].index.intersection(part[b].index)
                    ga, gb = part[a].loc[common], part[b].loc[common]
                    ok = (ga[f"score:{c}"].notna() & gb[f"score:{c}"].notna()).values
                    ga, gb = ga[ok], gb[ok]
                    if len(ga) < 20 or min((ga.faithful == 1).sum(), (ga.faithful == 0).sum()) < 5:
                        continue
                    u, inv = np.unique(cluster[ga.base.values], return_inverse=True)
                    draws = [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(B)]
                    w = np.concatenate([np.ones((1, len(u))), np.stack(draws)])[:, inv].astype(np.float32)
                    qa, qb = measures(ga, c, w), measures(gb, c, w)
                    row = {**head, "edited": a, "reference": b, "n": len(ga)}
                    for k in qa:
                        dd = qa[k] - qb[k]
                        row.update({f"{k}_edited": float(qa[k][0]), f"{k}_reference": float(qb[k][0]),
                                    f"{k}_d": float(dd[0]), f"{k}_lo": ci(dd[1:])[0], f"{k}_hi": ci(dd[1:])[1],
                                    f"{k}_sig": sig(dd[1:])})
                    contrasts.append(row)
    write(args.out, "values", values)
    write(args.out, "contrasts", contrasts)
    v = pd.DataFrame(values)
    t = v[v.genre != "all"].groupby(["experiment", "condition", "genre"]).bacc.mean().unstack()[GENRES]
    t["gap"] = t.max(axis=1) - t.min(axis=1)
    write(args.out, "genre_gap", t.reset_index())


if __name__ == "__main__":
    main()

"""RQ2, natural data: how genres and verifiers differ along the analysis dimensions, and whether a verifier enters or
leaves the frontier of a genre through its quality or its latency. (Table 3; appendix)

  python -m genrecheck.analysis.rq2 --tables results/tables --out results/rq2

Outputs
  profiles.csv         value of each genre on each dimension, with the difference to the other genres
  levels.csv           quality and latency of every verifier on each level of each dimension
  level_contrast.csv   last level minus first level, with intervals
  genre_levels.csv     mean quality over the verifiers of each genre on each level, against the other genres
  frontier_causes.csv  frontier changes of each genre against all genres, and their cause
"""
import numpy as np

from genrecheck.analysis.common import NAMES, REFERENCE, Study, arguments, ci, on_frontier, sig, write
from genrecheck.analysis.dimensions import LEVELS, Dimensions
from genrecheck.common import GENRES


def profiles(study, dims):
    x, t = dims.x, dims.traced
    measures = {"density": (x.density, t), "multiple_places": ((x.dispersion > 0).astype(float), t),
                "dispersion": (x.dispersion, t), "abstractiveness": (1 - x.overlap, t),
                "context_target": (x.context_target, t & x.context_target.notna()),
                "context_source": (x.context_source, t & x.context_source.notna()),
                "has_numbers": ((x.numbers != "none").astype(float), t & x.numbers.notna()),
                "derived_numbers": ((x.numbers == "derived").astype(float), t & x.numbers.notna())}
    rows = []
    for name, (v, base) in measures.items():
        v, base = v.values.astype(float), np.asarray(base)
        mean = lambda m: (v[m].mean(), study.W[:, m] @ v[m] / study.W[:, m].sum(1))
        rows.append({"genre": "all", "dimension": name, "value": 100 * v[base].mean(), "n": int(base.sum())})
        for g in GENRES:
            (a, ab), (r, rb) = mean(base & study.genre[g]), mean(base & ~study.genre[g])
            lo, hi = ci(100 * (ab - rb))
            rows.append({"genre": g, "dimension": name, "value": 100 * a, "n": int((base & study.genre[g]).sum()),
                         "others": 100 * r, "d": 100 * (a - r), "d_lo": lo, "d_hi": hi, "d_sig": sig(ab - rb)})
    return rows


def level_quality(study, dims):
    rows, contrast = [], []
    for name, levels in LEVELS.items():
        masks = {v: dims.level[name] == v for v in levels}
        for c in study.verifiers:
            q = {v: study.quality(c, m) for v, m in masks.items()}
            for v, m in masks.items():
                r = {"dimension": name, "level": v, "config": c, "verifier": NAMES[c], "n": int(m.sum()),
                     "unsupported": int((m & (study.y == 0)).sum()),
                     "latency_ms": None if c == REFERENCE else study.latency_of(c, m)}
                for k, (p, b) in q[v].items():
                    r[k] = p
                    r[k + "_lo"], r[k + "_hi"] = ci(b)
                rows.append(r)
            first, last = q[levels[0]], q[levels[-1]]
            for k in first:
                dd = last[k][1] - first[k][1]
                contrast.append({"dimension": name, "config": c, "verifier": NAMES[c], "metric": k,
                                 "first": first[k][0], "last": last[k][0], "d": last[k][0] - first[k][0],
                                 "d_lo": ci(dd)[0], "d_hi": ci(dd)[1], "d_sig": sig(dd)})
    return rows, contrast


def genre_levels(study, dims):
    rows = []
    for name, levels in LEVELS.items():
        for v in levels:
            at = dims.level[name] == v
            for g in GENRES:
                m, o = at & study.genre[g], at & ~study.genre[g]
                if not (study.enough(m) and study.enough(o)):
                    continue
                qm, qo = ([study.quality(c, z) for c in study.verifiers] for z in (m, o))
                r = {"dimension": name, "level": v, "genre": g, "n": int(m.sum())}
                for k in qm[0]:
                    r[k], r[k + "_others"] = (float(np.mean([q[k][0] for q in z])) for z in (qm, qo))
                    dd = np.mean([q[k][1] for q in qm], 0) - np.mean([q[k][1] for q in qo], 0)
                    r[k + "_gap_lo"], r[k + "_gap_hi"] = ci(dd)
                    r[k + "_gap_sig"] = sig(dd)
                rows.append(r)
    return rows


def frontier_causes(study):
    """Recompute the frontier of a genre with latency, or quality, held at its value on all genres. A change that still
    appears with latency held comes from quality, and the other way round."""
    names = study.local
    value = {st: (np.array([study.bacc(study.pred[c], study.all if st == "all" else study.genre[st])[0] for c in names]),
                  np.array([study.latency(c, None if st == "all" else [st]) for c in names])) for st in ["all"] + GENRES}
    q0, l0 = value["all"]
    base, rows = on_frontier(q0, l0), []
    for g in GENRES:
        q, l = value[g]
        now, by_quality, by_latency = on_frontier(q, l), on_frontier(q, l0), on_frontier(q0, l)
        for i in np.flatnonzero(now != base):
            same = (bool(by_quality[i] == now[i]), bool(by_latency[i] == now[i]))
            rows.append({"genre": g, "verifier": NAMES[names[i]], "change": "joins" if now[i] else "leaves",
                         "cause": {(True, False): "quality", (False, True): "latency", (True, True): "either",
                                   (False, False): "both"}[same],
                         "d_bacc": q[i] - q0[i], "latency_ratio": l[i] / l0[i]})
    return rows


def main():
    args = arguments(__doc__)
    study = Study(args.tables)
    dims = Dimensions(study, args.tables)
    write(args.out, "profiles", profiles(study, dims))
    levels, contrast = level_quality(study, dims)
    write(args.out, "levels", levels)
    write(args.out, "level_contrast", contrast)
    write(args.out, "genre_levels", genre_levels(study, dims))
    write(args.out, "frontier_causes", frontier_causes(study))


if __name__ == "__main__":
    main()

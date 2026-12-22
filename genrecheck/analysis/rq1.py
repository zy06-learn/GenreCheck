"""RQ1: does verifier efficiency transfer across genres? (Table 2, Figure 2)

  python -m genrecheck.analysis.rq1 --tables results/tables --out results/rq1

Outputs
  selection.csv  configurations of each method and the selected one
  quality.csv    quality of every verifier on all genres and in each genre, with the paired difference to all genres
  frontier.csv   quality, latency, frontier membership and gap to the frontier, on all genres and in each genre
"""
import numpy as np

from genrecheck.analysis.common import NAMES, Study, arguments, ci, on_frontier, sig, write
from genrecheck.common import GENRES


def frontier_rows(study, quality, metrics=("bacc", "auroc")):
    """quality: (config, setting) -> metrics. The gap is the best quality among verifiers at most as slow, minus the
    verifier's own quality (0 on the frontier)."""
    rows = []
    for m in metrics:
        for st in ["all"] + GENRES:
            lat = {c: study.latency(c, None if st == "all" else [st]) for c in study.local}
            q = {c: quality[c, st][m] for c in study.local}
            front = on_frontier([q[c][0] for c in study.local], [lat[c] for c in study.local])
            for c, on in zip(study.local, front):
                as_fast = [o for o in study.local if lat[o] <= lat[c]]
                gap_b = np.max([q[o][1] for o in as_fast], 0) - q[c][1]
                rows.append({"metric": m, "setting": st, "config": c, "verifier": NAMES[c], "latency_ms": lat[c],
                             "quality": q[c][0], "gap": max(q[o][0] for o in as_fast) - q[c][0],
                             "gap_lo": ci(gap_b)[0], "gap_hi": ci(gap_b)[1], "on_frontier": bool(on)})
    return rows


def main():
    args = arguments(__doc__)
    study = Study(args.tables)
    write(args.out, "selection", study.selection)
    quality = {(c, st): study.quality(c, study.all if st == "all" else study.genre[st])
               for c in study.verifiers for st in ["all"] + GENRES}
    rows = []
    for (c, st), q in quality.items():
        r = {"config": c, "verifier": NAMES[c], "setting": st}
        for m, (p, b) in q.items():
            r[m] = p
            r[m + "_lo"], r[m + "_hi"] = ci(b)
            if st != "all":
                p0, b0 = quality[c, "all"][m]
                r[m + "_d"], r[m + "_sig"] = p - p0, sig(b - b0)
        rows.append(r)
    write(args.out, "quality", rows)
    write(args.out, "frontier", frontier_rows(study, quality))


if __name__ == "__main__":
    main()

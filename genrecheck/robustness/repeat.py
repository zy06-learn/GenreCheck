"""Repeatability: two further runs of the local verifiers on the stratified sample against the main run.

  python -m genrecheck.robustness.repeat --repeats results/repeat1 results/repeat2 --sample sample --out results/repeat

Outputs
  latency.csv   per verifier: median relative difference of the latency of a genre x length level between the two
                repeats and between the first repeat and the main run, with rank correlations
  frontier.csv  per genre: rank correlation (Kendall) of the verifiers' latencies and whether the BAcc-latency frontier
                stays the same when the latency of a repeat replaces that of the main run
  scores.csv    per verifier and repeat: largest score difference and rank correlation with the main run
"""
from pathlib import Path

import numpy as np
import pandas as pd

from genrecheck.analysis.common import NAMES, Study, arguments, on_frontier, write
from genrecheck.common import GENRES, read_jsonl


def level_latency(rows):
    """ms per target of every level; rows: (level, attempted, seconds)"""
    x = pd.DataFrame(rows, columns=["level", "attempted", "seconds"]).groupby("level").sum()
    return 1000 * x.seconds / x.attempted


def main():
    args = arguments(__doc__, repeats=(["results/repeat1", "results/repeat2"], "run directories of the two repeats"),
                     sample=("sample", "stem of the sample file"))
    study = Study(args.tables, n_boot=1)
    main_cost = pd.read_csv(Path(args.tables) / "batches.csv")
    size = main_cost.groupby(["config", "level"]).attempted.sum().groupby("level").max()  # targets of the main run
    lat, scores = {}, []
    for c in study.local:
        lat[c, "main"] = level_latency(main_cost[main_cost.config == c][["level", "attempted", "elapsed_s"]].values)
        for i, run in enumerate(args.repeats, 1):
            path = Path(run) / c / args.sample
            lat[c, f"repeat{i}"] = level_latency([(b["metadata"]["src_bin"], b["attempted_count"], b["batch_elapsed_s"])
                                                  for b in read_jsonl(path / "cost.jsonl")])
            new = study.d.id.map({r["id"]: r["score"] for r in read_jsonl(path / "scores.jsonl")}).astype(float).values
            ok = ~np.isnan(new) & ~np.isnan(study.scores[c])
            a, b = pd.Series(new[ok]), pd.Series(study.scores[c][ok])
            scores.append({"verifier": NAMES[c], "repeat": i, "n": int(ok.sum()), "max_difference": (a - b).abs().max(),
                           "share_equal": 100 * ((a - b).abs() <= 1e-4).mean(), "spearman": a.corr(b, "spearman")})
    write(args.out, "scores", scores)

    rows = []
    for c in study.local:
        x = pd.DataFrame({k: lat[c, k] for k in ("main", "repeat1", "repeat2")}).dropna()
        rows.append({"verifier": NAMES[c], "levels": len(x),
                     "difference_repeats": 100 * ((x.repeat1 - x.repeat2).abs() / x.repeat1).median(),
                     "difference_main": 100 * ((x.repeat1 - x.main).abs() / x.main).median(),
                     "spearman_repeats": x.repeat1.corr(x.repeat2, "spearman"),
                     "spearman_main": x.repeat1.corr(x.main, "spearman")})
    write(args.out, "latency", rows)

    def latency(c, run, genre):
        x = lat[c, run]
        x = x[[genre == "all" or level.startswith(genre + "|") for level in x.index]]
        x = x[x.index.isin(lat[c, "repeat1"].index)]
        return np.average(x, weights=size[x.index])

    rows = []
    for g in ["all"] + GENRES:
        q = [study.point_bacc(study.pred[c], study.all if g == "all" else study.genre[g]) for c in study.local]
        l = {run: pd.Series([latency(c, run, g) for c in study.local]) for run in ("main", "repeat1", "repeat2")}
        front = {run: on_frontier(q, v) for run, v in l.items()}
        rows.append({"setting": g, **{f"kendall_{r}": l[r].corr(l["main"], "kendall") for r in ("repeat1", "repeat2")},
                     **{f"same_frontier_{r}": bool((front[r] == front["main"]).all()) for r in ("repeat1", "repeat2")}})
    write(args.out, "frontier", rows)


if __name__ == "__main__":
    main()

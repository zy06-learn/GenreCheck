"""Prompt and model of the LLM judges: each judge of the paper against a variant on the stratified sample.

  python -m genrecheck.robustness.judges --runs results/runs --sample sample --out results/judges

Per genre: AUROC and BAcc of both (one threshold per judge, fit on the whole sample) and the AUROC difference with a
95% interval from 1,000 bootstrap resamples of source clusters. The values describe the sample, which has equal numbers
of targets per genre and length, not the natural distribution.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from genrecheck.analysis.common import B, SEED, arguments, best_threshold, ci, write
from genrecheck.analysis.rq2_controlled import weighted_auroc
from genrecheck.common import GENRES, read_jsonl

# variant -> judge of the paper
VARIANTS = {"llm-qwen3.5-9b-direct": "judge-qwen3.5-9b-aggrefact",
            "judge-claude-sonnet-5.5-direct-conf": "judge-claude-sonnet-5.5-conf",
            "judge-claude-opus-5.5-conf": "judge-claude-sonnet-5.5-conf"}


def bacc(s, y, threshold):
    p = s >= threshold
    return 50 * (p[y == 1].mean() + (~p[y == 0]).mean())


def main():
    args = arguments(__doc__, runs=("results/runs", "directory of the runs on the sample"),
                     sample=("sample", "stem of the sample file"))
    targets = pd.read_csv(Path(args.tables) / "targets.csv.gz").query("noncheckable == 0")
    rng, rows, order = np.random.default_rng(SEED), [], []
    for variant, judge in VARIANTS.items():
        score = {r["id"]: r["score"] for r in read_jsonl(Path(args.runs) / variant / args.sample / "scores.jsonl")}
        d = targets.assign(variant=targets.id.map(score).astype(float), judge=targets[judge])
        d = d[d.variant.notna() & d.judge.notna()]
        thresholds = {k: best_threshold(d[k].values, d.faithful.values) for k in ("judge", "variant")}
        for g in ["all"] + GENRES:
            x = d if g == "all" else d[d.genre == g]
            y = x.faithful.values
            code = x.source_cluster_id.astype("category").cat.codes.values
            n = code.max() + 1
            w = np.stack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)])[:, code]
            auroc = {k: 100 * weighted_auroc(x[k].values, y, w) for k in thresholds}
            diff = auroc["variant"] - auroc["judge"]
            rows.append({"variant": variant, "judge": judge, "setting": g, "n": len(x), "unsupported": int((y == 0).sum()),
                         **{f"auroc_{k}": v[0] for k, v in auroc.items()}, "auroc_d": diff[0],
                         "auroc_lo": ci(diff[1:])[0], "auroc_hi": ci(diff[1:])[1],
                         **{f"bacc_{k}": bacc(x[k].values, y, t) for k, t in thresholds.items()}})
        q = pd.DataFrame([r for r in rows if r["variant"] == variant and r["setting"] != "all"])
        order.append({"variant": variant, **{f"spearman_genres_{m}": q[f"{m}_judge"].corr(q[f"{m}_variant"], "spearman")
                                             for m in ("auroc", "bacc")}})
    write(args.out, "judges", rows)
    write(args.out, "genre_order", order)


if __name__ == "__main__":
    main()

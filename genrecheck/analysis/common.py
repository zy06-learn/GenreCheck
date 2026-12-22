"""Shared base of all analyses: the target table, out-of-fold decisions, metrics, latency and the paired bootstrap.

Every analysis builds one `Study`, so all numbers share the same targets, verifiers, folds and resamples.

- Targets: all targets with checkable content.
- Decisions: a score is turned into a decision with the threshold that maximizes balanced accuracy (BAcc) on all
  genres, fit by five-fold cross-validation over source clusters; the same threshold is used in every genre.
- Verifiers: for each method, the configuration with the highest BAcc on all genres.
- Intervals: 1,000 bootstrap resamples of source clusters, shared by every statistic (paired).
- Latency: batch wall-clock time per attempted target. A target without a score is a failure and counts in latency.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from genrecheck.common import GENRES, SRC_BINS

BINS = [name for _, name in SRC_BINS]
# configuration -> display name
NAMES = {"summac-zs-vitc-fullread": "SummaC-ZS", "summac-conv-vitc": "SummaC-Conv", "infuse": "InFusE",
         "alignscore-base": "AlignScore-base", "alignscore-large": "AlignScore-large",
         "minicheck-rbta": "MiniCheck-RoBERTa", "minicheck-dbta": "MiniCheck-DeBERTa",
         "minicheck-ft5": "MiniCheck-FT5", "minicheck-bespoke7b": "Bespoke-MiniCheck-7B",
         "factcg-official": "FactCG", "factcc-official": "FactCC (truncated)", "factcc-chunked": "FactCC",
         "hhem-2.1-open": "HHEM-2.1-Open", "hhem-1.0-open": "HHEM-1.0-Open",
         "judge-qwen3.5-0.8b-aggrefact": "Qwen3.5-0.8B", "judge-qwen3.5-2b-aggrefact": "Qwen3.5-2B",
         "judge-qwen3.5-4b-aggrefact": "Qwen3.5-4B", "judge-qwen3.5-9b-aggrefact": "Qwen3.5-9B",
         "judge-claude-sonnet-5.5-conf": "Claude Sonnet 5.5", "lex-rougeL-p": "ROUGE-L"}
# method -> its configurations; the best one on all genres represents the method
METHODS = {"SummaC": ["summac-zs-vitc-fullread", "summac-conv-vitc"], "InFusE": ["infuse"],
           "AlignScore": ["alignscore-base", "alignscore-large"],
           "MiniCheck": ["minicheck-rbta", "minicheck-dbta", "minicheck-ft5", "minicheck-bespoke7b"],
           "FactCG": ["factcg-official"], "FactCC": ["factcc-official", "factcc-chunked"],
           "HHEM": ["hhem-2.1-open", "hhem-1.0-open"],
           "Qwen judge": ["judge-qwen3.5-0.8b-aggrefact", "judge-qwen3.5-2b-aggrefact", "judge-qwen3.5-4b-aggrefact",
                          "judge-qwen3.5-9b-aggrefact"],
           "ROUGE-L": ["lex-rougeL-p"], "Claude": ["judge-claude-sonnet-5.5-conf"]}
REFERENCE = "judge-claude-sonnet-5.5-conf"  # API model: quality reference, no latency
B, K, SEED = 1000, 5, 20261124
MIN_CELL, MIN_CLASS = 100, 20  # a group is reported with at least 100 targets and 20 of each class
TOL = 2.0  # tolerance of transfer, in BAcc points


def ci(a):
    return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]


def sig(a):
    lo, hi = ci(a)
    return bool(lo > 0 or hi < 0)


def best_threshold(s, y):
    """score threshold with the highest balanced accuracy"""
    o = np.argsort(-s, kind="mergesort")
    s_, y_ = s[o], y[o]
    tp, fp = np.cumsum(y_), np.cumsum(1 - y_)
    P, N = y_.sum(), len(y_) - y_.sum()
    last = np.append(s_[1:] != s_[:-1], True)
    ba = 0.5 * (tp / max(P, 1) + (N - fp) / max(N, 1))
    ba[~last] = -1
    return float(s_[int(np.argmax(ba))])


def on_frontier(quality, latency):
    """mask of the points that no other point beats: at most as slow and more accurate"""
    q, l = np.asarray(quality), np.asarray(latency)
    return np.array([not ((l <= l[i]) & (q > q[i])).any() for i in range(len(q))])


class Study:
    """tables: directory with targets.csv.gz (one row per target, one score column per configuration) and batches.csv
    (one row per timed batch), written by genrecheck.analysis.tables."""

    def __init__(self, tables, n_boot=B):
        tables = Path(tables)
        rng = np.random.default_rng(SEED)
        d = pd.read_csv(tables / "targets.csv.gz")
        self.d = d = d[d.noncheckable == 0].reset_index(drop=True)
        self.y = d.faithful.values.astype(int)  # 1 = supported
        self.cluster = d.source_cluster_id.astype("category").cat.codes.values
        n = self.cluster.max() + 1
        self.fold = rng.permutation(np.arange(n) % K)[self.cluster]
        draw = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)])[:n_boot]
        self.W = draw[:, self.cluster].astype(np.float32)  # resample x target weights
        self.B = n_boot
        self.all = np.ones(len(d), bool)
        self.genre = {g: (d.genre == g).values for g in GENRES}
        self.cell = {(g, b): self.genre[g] & (d.src_bin == b).values for g in GENRES for b in BINS}
        self.eligible = [k for k, m in self.cell.items() if self.enough(m)]
        self.cell_key = (d.genre + "|" + d.src_bin).values

        cost = pd.read_csv(tables / "batches.csv")
        cost[["genre", "bin"]] = cost.level.str.split("|", n=1, expand=True)
        self.cost = cost.groupby(["config", "genre", "bin"])[["elapsed_s", "attempted"]].sum()

        self.scores = {c: d[c].values.astype(float) for c in NAMES if c in d}
        self.pred = {c: self.oof(s) for c, s in self.scores.items()}
        rows = [{"method": m, "config": c, "bacc": 100 * self.point_bacc(self.pred[c], self.all)}
                for m, cs in METHODS.items() for c in cs if c in self.scores]
        sel = pd.DataFrame(rows)
        sel["selected"] = sel.index.isin(sel.groupby("method").bacc.idxmax())
        self.selection = sel
        chosen = set(sel[sel.selected].config)
        self.verifiers = [c for c in NAMES if c in chosen]
        self.local = [c for c in self.verifiers if c != REFERENCE]

    # ---------------------------------------------------------------- decisions
    def enough(self, m):
        return m.sum() >= MIN_CELL and (self.y[m] == 1).sum() >= MIN_CLASS and (self.y[m] == 0).sum() >= MIN_CLASS

    def threshold(self, c, m):
        m = m & ~np.isnan(self.scores[c])
        return best_threshold(self.scores[c][m], self.y[m])

    def decide(self, c, thr):
        s = self.scores[c]
        return np.where(np.isnan(s), np.nan, (s >= thr).astype(float))

    def oof(self, s, within=None):
        """out-of-fold decisions; thresholds are fit on the targets in `within` (default: all genres)"""
        ok = ~np.isnan(s) if within is None else within & ~np.isnan(s)
        pred = np.full(len(s), np.nan)
        for k in range(K):
            fit, app = ok & (self.fold != k), ok & (self.fold == k)
            if app.any():
                pred[app] = s[app] >= best_threshold(s[fit], self.y[fit])
        return pred

    # ---------------------------------------------------------------- metrics (point value, resampled values), 0-1
    def point_bacc(self, pred, m):
        m = m & ~np.isnan(pred)
        p, y = pred[m] == 1, self.y[m]
        return float(0.5 * (p[y == 1].mean() + (~p[y == 0]).mean()))

    def rates(self, pred, m):
        """TPR, TNR and their resampled values on the scored targets in m"""
        m = m & ~np.isnan(pred)
        p, y, w = pred[m] == 1, self.y[m], self.W[:, m]
        tpr_b = w[:, (y == 1) & p].sum(1) / w[:, y == 1].sum(1)
        tnr_b = w[:, (y == 0) & ~p].sum(1) / w[:, y == 0].sum(1)
        return float(p[y == 1].mean()), float((~p[y == 0]).mean()), tpr_b, tnr_b

    def bacc(self, pred, m):
        """balanced accuracy x 100"""
        tpr, tnr, tpr_b, tnr_b = self.rates(pred, m)
        return 50 * (tpr + tnr), 50 * (tpr_b + tnr_b)

    def auroc(self, s, m):
        """weighted Mann-Whitney statistic, ties count one half"""
        m = m & ~np.isnan(s)
        sv, y = s[m], self.y[m]
        o = np.argsort(sv, kind="mergesort")
        sv, y = sv[o], y[o]
        starts = np.flatnonzero(np.r_[True, sv[1:] != sv[:-1]])
        out = []
        for w in (np.ones((1, len(sv)), np.float32), self.W[:, m][:, o]):
            wn = np.add.reduceat(w * (y == 0), starts, axis=1)
            wp = np.add.reduceat(w * (y == 1), starts, axis=1)
            below = np.cumsum(wn, 1) - wn
            out.append((wp * (below + 0.5 * wn)).sum(1) / (wp.sum(1) * wn.sum(1)))
        return float(out[0][0]), out[1]

    def quality(self, c, m):
        """{metric: (point, resampled)} x 100 with the all-genre thresholds"""
        tpr, tnr, tpr_b, tnr_b = self.rates(self.pred[c], m)
        a, a_b = self.auroc(self.scores[c], m)
        return {"bacc": (50 * (tpr + tnr), 50 * (tpr_b + tnr_b)), "auroc": (100 * a, 100 * a_b),
                "fnr": (100 * (1 - tpr), 100 * (1 - tpr_b)), "fpr": (100 * (1 - tnr), 100 * (1 - tnr_b))}

    # ---------------------------------------------------------------- latency (ms per target)
    def latency(self, c, genres=None, bins=None):
        x = self.cost.loc[c]
        if genres is not None:
            x = x[x.index.get_level_values("genre").isin(genres)]
        if bins is not None:
            x = x[x.index.get_level_values("bin").isin(bins)]
        return float(1000 * x.elapsed_s.sum() / x.attempted.sum()) if x.attempted.sum() else None

    def latency_of(self, c, m):
        """target-weighted mean of the timed genre x length cells of the targets in m"""
        keys, counts = np.unique(self.cell_key[m], return_counts=True)
        lat = [self.latency(c, *[[p] for p in k.split("|", 1)]) for k in keys]
        pairs = [(l, n) for l, n in zip(lat, counts) if l is not None]
        return float(sum(l * n for l, n in pairs) / sum(n for _, n in pairs))


def arguments(doc, **extra):
    """--tables, --out and the analysis-specific inputs given as name=(default, help)"""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", default="results/tables", help="directory written by genrecheck.analysis.tables")
    ap.add_argument("--out", required=True, help="output directory (must not exist)")
    for name, (default, text) in extra.items():
        ap.add_argument("--" + name.replace("_", "-"), default=default, help=text,
                        nargs="+" if isinstance(default, list) else None)
    args = ap.parse_args()
    args.out = Path(args.out)
    args.out.mkdir(parents=True, exist_ok=False)
    return args


def write(out, name, rows):
    """csv for rows or a data frame, json for a dict"""
    if isinstance(rows, dict):
        (out / f"{name}.json").write_text(json.dumps(rows, indent=1, default=float))
    else:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)

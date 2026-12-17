"""Balanced accuracy for E1 (CPU only), next to AUROC and cost.

  PYTHONPATH=src envs/main/bin/python scripts/analyze_bacc.py results/e1_20261021

Same gold, "complete" parents and aggregation as analyze_e1.py (summary level: whole / min / mean; sentence level:
eligible sentences of the 4 sentence-labelled datasets). Faithful is the positive class; higher score = more faithful.
BAcc = (TPR + TNR) / 2 per dataset, macro over datasets, at three thresholds:
  @0.5     the verifier's natural cut-off, no tuning
  cv       per-dataset threshold maximizing BAcc on the other half (2-fold, folds by source document group, so a
           document never sits on both sides); every item is scored by a threshold that never saw it
  oracle   per-dataset threshold maximizing BAcc on the evaluated items themselves (optimistic ceiling)
Writes <run>/analysis/bacc_{main,per_dataset}.csv.
"""
import collections
import csv
import hashlib
import json
import os
import re
import sys

import numpy as np

from svb.common import TRACKS, summary_only_sentences

RUN = sys.argv[1] if __name__ == "__main__" else None  # importable for analyze_sweeps.py
OUT = os.path.join(RUN, "analysis") if RUN else None
GOLD = {"Supported": 1, "Unsupported": 0}


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


parents = {g["id"]: g for g in read_jsonl(TRACKS / "indexes/summary_gold_and_strata.jsonl")}
targets = {g["id"]: g for g in read_jsonl(TRACKS / "indexes/sentence_gold_and_strata.jsonl")}
by_parent = collections.defaultdict(list)
for t in targets.values():
    by_parent[t["parent_id"]].append(t)
complete = {p for p, ts in by_parent.items() if all(t["status"] in ("eligible", "non_factual") for t in ts)}
no_fact = {t["id"] for t in targets.values() if t["status"] == "non_factual"}
no_fact |= {r["id"] for r in summary_only_sentences() if not re.search(r"\w", r["summary"])}


def fold(group_id):
    return int(hashlib.sha1(str(group_id).encode()).hexdigest(), 16) % 2


def bacc(y, s, thr):
    y, s = np.asarray(y), np.asarray(s)
    p, n = y == 1, y == 0
    if not p.any() or not n.any():
        return None
    return ((s[p] >= thr).mean() + (s[n] < thr).mean()) / 2


def best_thr(y, s):
    y, s = np.asarray(y), np.asarray(s)
    if not (y == 1).any() or not (y == 0).any():
        return 0.5
    order = np.argsort(s, kind="stable")
    ss, yy = s[order], y[order]
    # predict faithful iff score >= ss[i]; candidates are the distinct scores
    npos, nneg = (yy == 1).sum(), (yy == 0).sum()
    cum_pos = np.concatenate([[0], np.cumsum(yy == 1)])  # positives strictly below index i
    cum_neg = np.concatenate([[0], np.cumsum(yy == 0)])
    first = np.concatenate([[True], ss[1:] != ss[:-1]])
    idx = np.flatnonzero(first)
    tpr = (npos - cum_pos[idx]) / npos
    tnr = cum_neg[idx] / nneg
    k = int(np.argmax(tpr + tnr))
    i = idx[k]
    return ss[i] - 1e-12 if i == 0 else (ss[i - 1] + ss[i]) / 2


def three(y, s, g, nat=0.5):
    """(@nat, cv, oracle) BAcc of one dataset; y, s, g = gold, score, document-group id; nat = natural cut-off."""
    f = np.array([fold(x) for x in g])
    y, s = np.asarray(y), np.asarray(s)
    pred = np.zeros(len(y), bool)
    for k in (0, 1):
        tr, te = f != k, f == k
        if tr.any() and te.any():
            pred[te] = s[te] >= best_thr(y[tr], s[tr])
    p, n = y == 1, y == 0
    cv = (pred[p].mean() + (~pred[n]).mean()) / 2 if p.any() and n.any() else None
    return bacc(y, s, nat), cv, bacc(y, s, best_thr(y, s))


def load(cfg, mode):
    d = os.path.join(RUN, cfg, mode)
    return read_jsonl(os.path.join(d, "scores.jsonl")) if os.path.exists(os.path.join(d, "scores.jsonl")) else None


def summary_scores(cfg):
    out = {}
    a = load(cfg, "A")
    if a:
        out["whole"] = {r["id"]: r["score"] for r in a}
    s = load(cfg, "S")
    if s:
        grp = collections.defaultdict(list)
        for r in s:
            if r["id"] not in no_fact:
                grp[r["parent_id"]].append(r["score"])
        out["min"] = {p: (min(v) if None not in v else None) for p, v in grp.items()}
        out["mean"] = {p: (sum(v) / len(v) if None not in v else None) for p, v in grp.items()}
    return out


def main():
    cfgs = sorted(d for d in os.listdir(RUN) if os.path.isdir(os.path.join(RUN, d)) and d != "analysis")
    per_ds, rows = [], []
    for cfg in cfgs:
        evals = []
        for agg, sc in summary_scores(cfg).items():
            evals.append((agg, "summary", {p: (GOLD.get(parents[p]["gold"]), v, parents[p]["source_group_id"], parents[p]["dataset"])
                                           for p, v in sc.items() if p in parents and (parents[p]["dataset"] == "AggreFact" or p in complete)}))
        s = load(cfg, "S")
        if s:
            evals.append(("sentence", "sentence", {r["id"]: (GOLD[targets[r["id"]]["gold"]], r["score"], targets[r["id"]]["source_group_id"], r["dataset"])
                                                   for r in s if r["id"] in targets and targets[r["id"]]["status"] == "eligible"}))
        for agg, level, d in evals:
            res = {}
            for ds in sorted({v[3] for v in d.values()}):
                x = [v for v in d.values() if v[3] == ds and v[0] in (0, 1) and v[1] is not None]
                if len({v[0] for v in x}) < 2:
                    continue
                b = three([v[0] for v in x], [v[1] for v in x], [v[2] for v in x])
                res[ds] = b
                per_ds.append(dict(config=cfg, level=level, agg=agg, dataset=ds, n=len(x),
                                   n_unfaithful=sum(v[0] == 0 for v in x), bacc_05=b[0], bacc_cv=b[1], bacc_oracle=b[2]))
            m = lambda k: float(np.mean([v[k] for v in res.values() if v[k] is not None]))
            rows.append(dict(config=cfg, level=level, agg=agg, n_datasets=len(res), bacc_05=m(0), bacc_cv=m(1), bacc_oracle=m(2)))
    os.makedirs(OUT, exist_ok=True)
    for name, rs in [("bacc_main", rows), ("bacc_per_dataset", per_ds)]:
        with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    print(f"{'config':30s} {'level':8s} {'agg':8s} {'n_ds':>4s} {'@0.5':>6s} {'cv':>6s} {'oracle':>6s}")
    for r in rows:
        print(f"{r['config']:30s} {r['level']:8s} {r['agg']:8s} {r['n_datasets']:4d} {r['bacc_05']:6.3f} {r['bacc_cv']:6.3f} {r['bacc_oracle']:6.3f}")


if __name__ == "__main__":
    main()

"""E1 analysis (CPU only): main table, cost model and strata from results/e1_20261021.

  PYTHONPATH=src envs/main/bin/python scripts/analyze_e1.py results/e1_20261021

Modes: A = whole summary (one score per summary); S = one score per sentence, aggregated per summary by min
("any error") and mean. Summary-level gold for the 4 sentence-labelled datasets is derived from the sentence
labels (any Unsupported sentence -> Unsupported), so summary-level quality uses parents whose every sentence has a
reliable label ("complete"), plus all AggreFact summaries; sentence-level quality uses eligible sentences only.
VeriGray-style No-Fact targets are excluded from aggregation.

Time: runs record wall time per timed batch (up to 500 items of one source bin, sorted by length), not per item.
Each item gets its batch's elapsed / attempted; batches that ended in an exception are dropped. A summary's
sentence-mode time is the sum over its sentences. Cost model: per verifier and mode, non-negative least squares
over batches, elapsed ~ a*items + b*source_tokens + c*claim_tokens (cl100k), reported per 1K tokens.

Writes <run>/analysis/{main_table,per_dataset,strata,cost_model,pareto}.csv and prints the main table.
"""
import collections
import csv
import json
import os
import re
import sys

import numpy as np
from scipy.optimize import nnls
from sklearn.metrics import roc_auc_score

from svb.common import TRACKS, summary_only_sentences

RUN = sys.argv[1]
OUT = os.path.join(RUN, "analysis")
GOLD = {"Supported": 1, "Unsupported": 0}


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


# ---------------------------------------------------------------- gold and strata
parents = {g["id"]: g for g in read_jsonl(TRACKS / "indexes/summary_gold_and_strata.jsonl")}
targets = {g["id"]: g for g in read_jsonl(TRACKS / "indexes/sentence_gold_and_strata.jsonl")}
by_parent = collections.defaultdict(list)
for t in targets.values():
    by_parent[t["parent_id"]].append(t)
complete = {p for p, ts in by_parent.items() if all(t["status"] in ("eligible", "non_factual") for t in ts)}
no_fact = {t["id"] for t in targets.values() if t["status"] == "non_factual"}
# punkt splits of summary-only datasets that hold no word (e.g. "!!!", "."): not claims, left out of aggregation
no_fact |= {r["id"] for r in summary_only_sentences() if not re.search(r"\w", r["summary"])}


def parent_info(pid):
    g = parents[pid]
    ts = [t for t in by_parent.get(pid, []) if t["status"] == "eligible"]
    n_u = sum(t["gold"] == "Unsupported" for t in ts)
    return dict(dataset=g["dataset"], gold=GOLD.get(g["gold"]), D_tokens=int(g["D_tokens"]),
                S_tokens=int(g["S_tokens"]), D_bin=g["D_bin"], n_sent=len(by_parent.get(pid, [])) or None,
                err_density=(n_u / len(ts)) if ts else None,
                complete=g["dataset"] == "AggreFact" or pid in complete)


def auroc(y, s):
    pairs = [(a, b) for a, b in zip(y, s) if a in (0, 1) and b is not None]
    if len({a for a, _ in pairs}) < 2:
        return None, len(pairs)
    return roc_auc_score([a for a, _ in pairs], [b for _, b in pairs]), len(pairs)


# ---------------------------------------------------------------- load one config/mode
def item_times(d):
    t = {}
    for c in read_jsonl(os.path.join(d, "cost.jsonl")):
        if c.get("batch_status") == "error" or not c["attempted_count"]:
            continue
        for i in c["sample_ids"]:
            t[i] = c["batch_elapsed_s"] / c["attempted_count"]
    return t


def load(cfg, mode):
    d = os.path.join(RUN, cfg, mode)
    if not os.path.exists(os.path.join(d, "scores.jsonl")):
        return None
    rows = read_jsonl(os.path.join(d, "scores.jsonl"))
    times = item_times(d)
    meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
    return rows, times, meta, read_jsonl(os.path.join(d, "cost.jsonl"))


def summary_scores(cfg):
    """{agg: {parent_id: (score, seconds, usd)}} for agg in whole / min / mean."""
    out = {}
    a = load(cfg, "A")
    if a:
        rows, times, _, _ = a
        out["whole"] = {r["id"]: (r["score"], times.get(r["id"]), r["aux"].get("usd", 0.0)) for r in rows}
    s = load(cfg, "S")
    if s:
        rows, times, _, _ = s
        grp = collections.defaultdict(list)
        for r in rows:
            if r["id"] not in no_fact:
                grp[r["parent_id"]].append(r)
        mn, me = {}, {}
        for pid, rs in grp.items():
            sc = [r["score"] for r in rs]
            sec = sum(times.get(r["id"], float("nan")) for r in rs)
            usd = sum(r["aux"].get("usd", 0.0) for r in rs)
            ok = None not in sc
            mn[pid] = (min(sc) if ok else None, sec, usd)
            me[pid] = (sum(sc) / len(sc) if ok else None, sec, usd)
        out["min"], out["mean"] = mn, me
    return out


def sentence_quality(cfg):
    s = load(cfg, "S")
    if not s:
        return {}
    res = {}
    rows = [r for r in s[0] if r["id"] in targets and targets[r["id"]]["status"] == "eligible"]
    for ds in sorted({r["dataset"] for r in rows}):
        x = [r for r in rows if r["dataset"] == ds]
        res[ds] = auroc([GOLD[targets[r["id"]]["gold"]] for r in x], [r["score"] for r in x])
    return res


# ---------------------------------------------------------------- cost model over batches
def cost_model(cfg, mode):
    s = load(cfg, mode)
    if not s:
        return None
    rows, _, _, costs = s
    tok = {r["id"]: (r["src_tokens"], r["sum_tokens"]) for r in rows}
    X, y = [], []
    for c in costs:
        if c.get("batch_status") == "error" or not c["attempted_count"]:
            continue
        ids = [i for i in c["sample_ids"] if i in tok]
        X.append([len(ids), sum(tok[i][0] for i in ids) / 1e3, sum(tok[i][1] for i in ids) / 1e3])
        y.append(c["batch_elapsed_s"])
    if len(y) < 3:
        return None
    X, y = np.array(X, float), np.array(y, float)
    coef, _ = nnls(X, y)
    pred = X @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / max(1e-12, ((y - y.mean()) ** 2).sum())
    return dict(config=cfg, mode=mode, n_batches=len(y), s_per_item=coef[0], s_per_1k_source_tok=coef[1],
                s_per_1k_claim_tok=coef[2], r2=r2)


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    cfgs = sorted(d for d in os.listdir(RUN) if os.path.isdir(os.path.join(RUN, d)) and d != "analysis")
    info = {pid: parent_info(pid) for pid in parents}
    per_ds, strata, main_rows, pareto = [], [], [], []
    for cfg in cfgs:
        sums = summary_scores(cfg)
        sq = sentence_quality(cfg)
        for agg, sc in sums.items():
            pids = [p for p in sc if p in info and info[p]["complete"]]
            dss = sorted({info[p]["dataset"] for p in pids})
            aus = {}
            for ds in dss:
                x = [p for p in pids if info[p]["dataset"] == ds]
                a, n = auroc([info[p]["gold"] for p in x], [sc[p][0] for p in x])
                sec = [sc[p][1] for p in x if sc[p][1] is not None and sc[p][1] == sc[p][1]]
                usd = sum(sc[p][2] for p in x)
                fail = sum(sc[p][0] is None for p in x)
                aus[ds] = a
                per_ds.append(dict(config=cfg, agg=agg, dataset=ds, auroc=a, n=n, fail=fail,
                                   s_per_summary=float(np.mean(sec)) if sec else None,
                                   usd_per_1k_summaries=1000 * usd / len(x) if x else None,
                                   sentence_auroc=(sq.get(ds) or (None,))[0] if agg != "whole" else None))
                pareto.append(dict(workload=ds, config=cfg, agg=agg, auroc=a,
                                   s_per_summary=float(np.mean(sec)) if sec else None))
            valid = [v for v in aus.values() if v is not None]
            sec_all = [sc[p][1] for p in pids if sc[p][1] is not None and sc[p][1] == sc[p][1]]
            main_rows.append(dict(config=cfg, agg=agg, macro_auroc=float(np.mean(valid)) if valid else None,
                                  n_datasets=len(valid), s_per_summary=float(np.mean(sec_all)) if sec_all else None,
                                  usd_per_1k=1000 * sum(sc[p][2] for p in pids) / len(pids) if pids else None,
                                  fail_rate=sum(sc[p][0] is None for p in pids) / len(pids) if pids else None,
                                  macro_sentence_auroc=(float(np.mean([v[0] for v in sq.values() if v[0] is not None]))
                                                        if agg != "whole" and sq else None)))
            # strata: source length bin and error density (unfaithful summaries only for density)
            for key, fn in [("D_bin", lambda p: info[p]["D_bin"]),
                            ("n_sent", lambda p: None if info[p]["n_sent"] is None else
                             ("1" if info[p]["n_sent"] == 1 else "2-4" if info[p]["n_sent"] <= 4 else
                              "5-8" if info[p]["n_sent"] <= 8 else "9+"))]:
                groups = collections.defaultdict(list)
                for p in pids:
                    if fn(p) is not None:
                        groups[fn(p)].append(p)
                for g, x in sorted(groups.items()):
                    a, n = auroc([info[p]["gold"] for p in x], [sc[p][0] for p in x])
                    sec = [sc[p][1] for p in x if sc[p][1] is not None and sc[p][1] == sc[p][1]]
                    strata.append(dict(config=cfg, agg=agg, factor=key, level=g, auroc=a, n=n,
                                       s_per_summary=float(np.mean(sec)) if sec else None))
            # error density: detection rate of unfaithful summaries by density bin vs all faithful ones
            pos = [p for p in pids if info[p]["gold"] == 1]
            for lo, hi, name in [(0, 0.25, "<25%"), (0.25, 0.5, "25-50%"), (0.5, 1.01, ">=50%")]:
                neg = [p for p in pids if info[p]["gold"] == 0 and info[p]["err_density"] is not None
                       and lo <= info[p]["err_density"] < hi]
                if neg:
                    a, n = auroc([1] * len(pos) + [0] * len(neg), [sc[p][0] for p in pos + neg])
                    strata.append(dict(config=cfg, agg=agg, factor="error_density", level=name, auroc=a, n=n,
                                       s_per_summary=None))
    models = [m for cfg in cfgs for mode in "AS" if (m := cost_model(cfg, mode))]
    # Pareto per workload: not dominated in (higher AUROC, lower seconds)
    for w in {p["workload"] for p in pareto}:
        pts = [p for p in pareto if p["workload"] == w and p["auroc"] is not None and p["s_per_summary"]]
        for p in pts:
            p["pareto"] = not any(q["auroc"] >= p["auroc"] and q["s_per_summary"] <= p["s_per_summary"]
                                  and (q["auroc"] > p["auroc"] or q["s_per_summary"] < p["s_per_summary"])
                                  for q in pts)
    for name, rows in [("main_table", main_rows), ("per_dataset", per_ds), ("strata", strata),
                       ("cost_model", models), ("pareto", pareto)]:
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, keys)
                w.writeheader()
                w.writerows(rows)
    fmt = lambda v, p=3: "-" if v is None else f"{v:.{p}f}"
    print(f"{'config':32s} {'agg':5s} {'macroAUROC':>10s} {'sentAUROC':>9s} {'s/summary':>10s} {'$/1K':>7s} {'fail':>6s}")
    for r in main_rows:
        print(f"{r['config']:32s} {r['agg']:5s} {fmt(r['macro_auroc']):>10s} {fmt(r['macro_sentence_auroc']):>9s} "
              f"{fmt(r['s_per_summary'], 3):>10s} {fmt(r['usd_per_1k'], 2):>7s} {fmt(r['fail_rate'], 3):>6s}")
    print("cost model (s per item / per 1K source tokens / per 1K claim tokens, R2):")
    for m in models:
        print(f"  {m['config']:32s} {m['mode']} {m['s_per_item']:.4f} {m['s_per_1k_source_tok']:.4f} "
              f"{m['s_per_1k_claim_tok']:.4f} R2={m['r2']:.2f} (n={m['n_batches']})")


if __name__ == "__main__":
    main()

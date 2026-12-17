"""Quality and cost per config from run outputs (results/<run>/<config>/<split>/{scores,cost}.jsonl).

Quality (protocol section 0.1): AUROC per dataset with faithful as the positive class (scores: higher = more
faithful), macro over datasets; per source bin, stratified AUROC (only pairs within the same dataset).
Thresholds come from dev only: one global threshold and one per dataset, each maximizing balanced accuracy;
test accuracy and balanced accuracy are reported under both. Failed items (score None) are excluded from the
quality metrics and reported through completion_rate.

Cost: each source bin is one timed batch, so an item's cost is its bin's amortized seconds per item;
a dataset's cost is the mean over its items and the headline cost is the equal-weight mean over datasets.

QCA: q = max(0, 2*AUROC - 1); x = log10(seconds per summary); QCA = q * clip((x_U - x) / (x_U - x_L), 0, 1),
with x_L / x_U = floor / ceil of log10 of the cheapest / most expensive config's dev cost in this evaluation.
Usage: PYTHONPATH=src python -m svb.evaluate --runs results/runs --out results/eval [--test-split test]
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from svb.common import SRC_BINS


def auroc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie), by ranks."""
    if not pos or not neg:
        return None
    allv = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg_rank = (i + j + 1) / 2  # 1-based average rank of the tie block
        rank_sum += avg_rank * sum(1 for k in range(i, j) if allv[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def stratified_auroc(rows):
    """Pair-weighted mean of per-dataset AUROC = AUROC over within-dataset pairs only."""
    num = den = 0.0
    for ds_rows in group(rows, "dataset").values():
        pos = [r["score"] for r in ds_rows if r["faithful"]]
        neg = [r["score"] for r in ds_rows if not r["faithful"]]
        a = auroc(pos, neg)
        if a is not None:
            num += a * len(pos) * len(neg)
            den += len(pos) * len(neg)
    return num / den if den else None


def group(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return out


def balanced_accuracy(rows, thr):
    pos = [r for r in rows if r["faithful"]]
    neg = [r for r in rows if not r["faithful"]]
    if not pos or not neg:
        return None
    tpr = sum(r["score"] >= thr for r in pos) / len(pos)
    tnr = sum(r["score"] < thr for r in neg) / len(neg)
    return (tpr + tnr) / 2


def accuracy(rows, thr):
    return sum((r["score"] >= thr) == r["faithful"] for r in rows) / len(rows) if rows else None


def best_threshold(rows):
    """Threshold maximizing balanced accuracy on dev (midpoints between consecutive distinct scores)."""
    s = sorted({r["score"] for r in rows})
    cands = [s[0] - 1] + [(a + b) / 2 for a, b in zip(s, s[1:])] + [s[-1] + 1]
    return max(cands, key=lambda t: (balanced_accuracy(rows, t) or 0))


def load(run_dir):
    rows = [json.loads(l) for l in open(run_dir / "scores.jsonl")]
    cost = {c["batch_id"]: c for c in map(json.loads, open(run_dir / "cost.jsonl"))}
    return rows, cost


def cost_per_item(rows, cost):
    per_ds = {ds: sum(cost[r["src_bin"]]["amortized_s_per_attempt"] for r in rs) / len(rs)
              for ds, rs in group(rows, "dataset").items()}
    return sum(per_ds.values()) / len(per_ds), per_ds


def evaluate(cfg_dir, test_split):
    dev, dev_cost = load(cfg_dir / "dev")
    test, test_cost = load(cfg_dir / test_split)
    ok = lambda rows: [r for r in rows if r["score"] is not None]
    dv, tv = ok(dev), ok(test)
    out = {"config": cfg_dir.name, "n_test": len(test), "completion_rate": len(tv) / len(test)}
    by_ds = group(tv, "dataset")
    out["auroc"] = {ds: auroc([r["score"] for r in rs if r["faithful"]], [r["score"] for r in rs if not r["faithful"]])
                    for ds, rs in by_ds.items()}
    vals = [a for a in out["auroc"].values() if a is not None]
    out["macro_auroc"] = sum(vals) / len(vals) if vals else None
    thr_global = best_threshold(dv)
    dev_by_ds = group(dv, "dataset")
    thr_ds = {ds: best_threshold(rs) for ds, rs in dev_by_ds.items()}
    out["thresholds"] = {"global": thr_global, "per_dataset": thr_ds}
    for name, thr_of in [("global", lambda ds: thr_global), ("per_dataset", lambda ds: thr_ds.get(ds, thr_global))]:
        ba = {ds: balanced_accuracy(rs, thr_of(ds)) for ds, rs in by_ds.items()}
        acc = {ds: accuracy(rs, thr_of(ds)) for ds, rs in by_ds.items()}
        out[f"ba_{name}"], out[f"acc_{name}"] = ba, acc
        out[f"macro_ba_{name}"] = sum(v for v in ba.values() if v is not None) / max(1, sum(v is not None for v in ba.values()))
        out[f"macro_acc_{name}"] = sum(acc.values()) / len(acc)
    out["by_bin"] = {}
    for _, b in SRC_BINS:
        rs = [r for r in tv if r["src_bin"] == b]
        if rs and b in test_cost:
            out["by_bin"][b] = {"n": len(rs), "n_pos": sum(r["faithful"] for r in rs),
                                "stratified_auroc": stratified_auroc(rs),
                                "s_per_item": test_cost[b]["amortized_s_per_attempt"]}
    out["s_per_item"], out["s_per_item_by_dataset"] = cost_per_item(test, test_cost)
    out["dev_s_per_item"], _ = cost_per_item(dev, dev_cost)
    meta = json.loads((cfg_dir / test_split / "meta.json").read_text())
    out["unique_parameters"] = meta["unique_parameters"]
    out["peak_gpu_bytes"] = max((c["memory_end"] or {}).get("gpu_peak_alloc_bytes", 0) for c in test_cost.values())
    return out


def qca(q_auroc, seconds, x_lo, x_hi):
    if q_auroc is None:
        return None
    x = math.log10(seconds)
    return max(0.0, 2 * q_auroc - 1) * min(1.0, max(0.0, (x_hi - x) / (x_hi - x_lo)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-split", default="test")
    args = ap.parse_args()
    runs, out_dir = Path(args.runs), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [evaluate(d, args.test_split) for d in sorted(runs.iterdir())
               if (d / "dev/scores.jsonl").exists() and (d / args.test_split / "scores.jsonl").exists()]
    if not results:
        raise SystemExit("no config with both dev and test results")
    x_lo = math.floor(math.log10(min(r["dev_s_per_item"] for r in results)))
    x_hi = math.ceil(math.log10(max(r["dev_s_per_item"] for r in results)))
    if x_hi == x_lo:
        x_hi += 1
    for r in results:
        r["qca_window_log10_s"] = [x_lo, x_hi]
        r["qca"] = qca(r["macro_auroc"], r["s_per_item"], x_lo, x_hi)
        r["qca_by_bin"] = {b: qca(v["stratified_auroc"], v["s_per_item"], x_lo, x_hi) for b, v in r["by_bin"].items()}
    for r in results:  # Pareto front on (cost, macro AUROC)
        r["pareto"] = r["macro_auroc"] is not None and not any(
            o is not r and o["macro_auroc"] is not None and o["s_per_item"] <= r["s_per_item"]
            and o["macro_auroc"] >= r["macro_auroc"]
            and (o["s_per_item"] < r["s_per_item"] or o["macro_auroc"] > r["macro_auroc"]) for o in results)
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    cols = ["config", "macro_auroc", "macro_ba_global", "macro_ba_per_dataset", "macro_acc_global",
            "s_per_item", "qca", "pareto", "completion_rate", "unique_parameters", "peak_gpu_bytes"]
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in sorted(results, key=lambda r: -(r["qca"] or 0)):
            w.writerow([r[c] for c in cols])
    print(f"{len(results)} configs -> {out_dir}; QCA window log10 s = [{x_lo}, {x_hi}]")


if __name__ == "__main__":
    main()

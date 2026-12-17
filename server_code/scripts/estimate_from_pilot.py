"""Full-run cost estimate and per-dataset AUROC from a pilot run.

  PYTHONPATH=src envs/main/bin/python scripts/estimate_from_pilot.py results/pilot_20261014

Time: each item gets its batch's wall time / attempted items; batches that ended in an exception are left out
(their time does not reflect finished work). The mean seconds per item of each (dataset, source bin) cell is
multiplied by that cell's full-track count, so the dataset-balanced pilot is reweighted to the real mix; a cell
missing from the pilot falls back to the bin mean. API judges: dollars (aux["usd"]) are extrapolated the same way.
Quality: AUROC per dataset (Supported positive, higher score = more faithful) and their unweighted mean; a
dataset with one class in the pilot is skipped.
"""
import collections
import glob
import json
import os
import sys

from sklearn.metrics import roc_auc_score

from svb.common import load_track

run = sys.argv[1]
full = {t: collections.Counter((r["dataset"], r["src_bin"]) for r in load_track(t)) for t in "AB"}


def cell_means(values):
    """values: {(dataset, bin): [x, ...]} -> per-cell mean and per-bin mean."""
    cell = {k: sum(v) / len(v) for k, v in values.items() if v}
    by_bin = collections.defaultdict(list)
    for (_, b), v in values.items():
        by_bin[b] += v
    return cell, {b: sum(v) / len(v) for b, v in by_bin.items() if v}


def extrapolate(values, track):
    cell, by_bin = cell_means(values)
    return sum(n * cell.get((ds, b), by_bin.get(b, 0.0)) for (ds, b), n in full[track].items())


tot_h, tot_usd = collections.defaultdict(float), collections.defaultdict(float)
print(f"{'config':24s} tr pilot_min est_full_h  est_full_usd fail macroAUROC  per-dataset AUROC")
for d in sorted(glob.glob(f"{run}/*/*")):
    cfg, t = d.split("/")[-2:]
    if t not in "AB" or not os.path.exists(d + "/meta.json"):
        continue
    rows = [json.loads(line) for line in open(d + "/scores.jsonl")]
    by_id = {r["id"]: r for r in rows}
    secs = collections.defaultdict(list)
    pilot_s = 0.0
    for line in open(d + "/cost.jsonl"):
        c = json.loads(line)
        pilot_s += c["batch_elapsed_s"]
        if c.get("batch_status") == "error" or not c["attempted_count"]:
            continue
        per_item = c["batch_elapsed_s"] / c["attempted_count"]
        for i in c["sample_ids"]:
            if i in by_id:
                secs[(by_id[i]["dataset"], by_id[i]["src_bin"])].append(per_item)
    usd = collections.defaultdict(list)
    for r in rows:
        if "usd" in r.get("aux", {}):
            usd[(r["dataset"], r["src_bin"])].append(r["aux"]["usd"])
    est_s = extrapolate(secs, t)
    est_usd = extrapolate(usd, t) if usd else 0.0
    per_ds = {}
    for ds in sorted({r["dataset"] for r in rows}):
        ok = [r for r in rows if r["dataset"] == ds and r["faithful"] in (0, 1) and r["score"] is not None]
        if len({r["faithful"] for r in ok}) == 2:
            per_ds[ds] = roc_auc_score([r["faithful"] for r in ok], [r["score"] for r in ok])
    macro = sum(per_ds.values()) / len(per_ds) if per_ds else float("nan")
    tot_h[cfg] += est_s / 3600
    tot_usd[cfg] += est_usd
    fails = sum(r["score"] is None for r in rows)
    print(f"{cfg:24s} {t} {pilot_s / 60:9.1f} {est_s / 3600:10.1f} {est_usd:13.2f} {fails:4d} {macro:10.3f}  "
          + " ".join(f"{ds[:10]}={a:.2f}" for ds, a in per_ds.items()))
print("est_full_h", {k: round(v, 1) for k, v in tot_h.items()}, "sum_h", round(sum(tot_h.values()), 1))
print("est_full_usd", {k: round(v, 2) for k, v in tot_usd.items() if v}, "sum_usd", round(sum(tot_usd.values()), 2))

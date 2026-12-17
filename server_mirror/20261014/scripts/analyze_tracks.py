"""Four-dimension analysis of verifier scores on the annotation tracks (BENCHMARK_SCOPE 2026-10-12 order):
Dim1 length -> Dim2 granularity -> Dim3 copying / generation mechanism -> Dim4 error type.

Quality: AUROC (Supported = positive, higher score = more faithful) and Unsupported AP (Unsupported = positive,
ranked by -score). Cost: per-item seconds = batch wall time / items in the batch (cost.jsonl). Items whose
score is None are failures: excluded from quality, counted in fail_rate. A stratum is "rankable" only with
>= 20 Supported, >= 20 Unsupported and >= 10 source groups (scope section 2); others still report N and cost.

  envs/main/bin/python scripts/analyze_tracks.py results/pilot_20261014
writes <run>/analysis/{dim1_length,dim2_granularity,dim2_paired,dim3_copy,dim3_mechanism,dim4_error,cost}.csv
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("~/projects/summary-verification-benchmark")
IDX = ROOT / "data/annotation_tracks_v1_20261011/indexes"
A_MAIN = ["AggreFact", "RAGTruth-Summary", "UniSumEval", "TofuEval", "DiverseSumm-LongFormFact"]
B_MAIN = A_MAIN[1:]
ERR_SETS = ["RAGTruth-Summary", "UniSumEval", "TofuEval", "DiaSumFact"]
COV_BINS = [(0.6, "[0,0.6)"), (0.8, "[0.6,0.8)"), (0.9, "[0.8,0.9)"), (1.0, "[0.9,1)")]
LEVEL = {"A": "summary", "B": "sentence"}


def cov_bin(c):
    if c is None:
        return None
    if c >= 1.0:
        return "=1"
    return next(name for edge, name in COV_BINS if c < edge)


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


def quality(rows):
    """rows: dicts with gold (1/0/None), score (float/None), group. Returns metrics dict."""
    lab = [r for r in rows if r["gold"] in (0, 1)]
    ok = [r for r in lab if r["score"] is not None]
    y = np.array([r["gold"] for r in ok])
    s = np.array([r["score"] for r in ok], dtype=float)
    n_s, n_u = int((y == 1).sum()), int((y == 0).sum())
    out = dict(N=len(lab), n_supported=n_s, n_unsupported=n_u, n_failed=len(lab) - len(ok),
               fail_rate=(len(lab) - len(ok)) / len(lab) if lab else None,
               n_groups=len({r["group"] for r in lab}), auroc=None, unsupported_ap=None)
    if n_s and n_u:
        out["auroc"] = float(roc_auc_score(y, s))
        out["unsupported_ap"] = float(average_precision_score(1 - y, -s))
    out["rankable"] = n_s >= 20 and n_u >= 20 and out["n_groups"] >= 10
    times = [r["sec"] for r in rows if r.get("sec") is not None]
    out["sec_per_item"] = float(np.mean(times)) if times else None
    return out


def load_run(run_dir):
    """config -> track -> id -> {score, sec}"""
    runs = defaultdict(dict)
    for p in sorted(Path(run_dir).glob("*/*/scores.jsonl")):
        cfg, track = p.parent.parent.name, p.parent.name
        sec = {}
        cost = p.parent / "cost.jsonl"
        if cost.exists():
            for c in read_jsonl(cost):
                n = c.get("attempted_count") or len(c["sample_ids"])
                for i in c["sample_ids"]:
                    sec[i] = c["batch_elapsed_s"] / n
        runs[cfg][track] = {r["id"]: {"score": r["score"], "sec": sec.get(r["id"]), "aux": r.get("aux", {})}
                            for r in read_jsonl(p)}
    return runs


def main(run_dir):
    run_dir = Path(run_dir)
    gold = {"A": {g["id"]: g for g in read_jsonl(IDX / "summary_gold_and_strata.jsonl")},
            "B": {g["id"]: g for g in read_jsonl(IDX / "sentence_gold_and_strata.jsonl")}}
    G = {"Supported": 1, "Unsupported": 0}
    runs = load_run(run_dir)
    out = defaultdict(list)

    def rows_for(cfg, track, ids):
        res = runs[cfg].get(track, {})
        for i in ids:
            if i in res:
                g = gold[track][i]
                yield dict(id=i, gold=G.get(g["gold"]), score=res[i]["score"], sec=res[i]["sec"],
                           group=g["source_group_id"], g=g)

    for cfg in sorted(runs):
        for track, main in (("A", A_MAIN), ("B", B_MAIN)):
            if track not in runs[cfg]:
                continue
            scored = list(rows_for(cfg, track, runs[cfg][track].keys()))
            # ---------------- Dim1: length strata (per dataset; A also by S length, B by target length/count)
            fields = ["D_bin", "S_bin", "target_count_bin"] + (["target_bin"] if track == "B" else [])
            for ds in main:
                part = [r for r in scored if r["g"]["dataset"] == ds]
                for field in fields:
                    buckets = defaultdict(list)
                    for r in part:
                        buckets[r["g"].get(field)].append(r)
                    for b, rs in sorted(buckets.items(), key=lambda kv: str(kv[0])):
                        out["dim1_length"].append(dict(config=cfg, track=track, dataset=ds, field=field, bin=b,
                                                       **quality(rs)))
            # ---------------- Dim2: per dataset at this granularity
            for ds in main:
                part = [r for r in scored if r["g"]["dataset"] == ds]
                if part:
                    out["dim2_granularity"].append(dict(config=cfg, track=track, dataset=ds, **quality(part)))
            main_rows = [r for r in scored if r["g"]["dataset"] in main]
            q = quality(main_rows)
            out["dim2_granularity"].append(dict(config=cfg, track=track, dataset="ALL_MAIN_micro", **q))
            # ---------------- Dim3: copying (coverage bins) and generation mechanism
            for ds in main + ["ALL_MAIN"]:
                part = main_rows if ds == "ALL_MAIN" else [r for r in scored if r["g"]["dataset"] == ds]
                buckets = defaultdict(list)
                for r in part:
                    buckets[cov_bin((r["g"].get("copy") or {}).get("coverage"))].append(r)
                for b, rs in sorted(buckets.items(), key=lambda kv: str(kv[0])):
                    out["dim3_copy"].append(dict(config=cfg, track=track, dataset=ds, coverage_bin=b, **quality(rs)))
            if track == "A":
                buckets = defaultdict(list)
                for r in main_rows:
                    g = r["g"]
                    buckets[(g["dataset"], g.get("generation_mode"), g.get("summary_origin"))].append(r)
                for (ds, mode, origin), rs in sorted(buckets.items(), key=lambda kv: str(kv[0])):
                    out["dim3_mechanism"].append(dict(config=cfg, track=track, dataset=ds, generation_mode=mode,
                                                      summary_origin=origin, **quality(rs)))
            # ---------------- cost summary
            secs = [r["sec"] for r in scored if r["sec"] is not None]
            meta_p = run_dir / cfg / track / "meta.json"
            meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
            out["cost"].append(dict(config=cfg, track=track, n_items=len(scored), n_failed=sum(r["score"] is None for r in scored),
                                    total_sec=float(np.sum(secs)) if secs else None,
                                    mean_sec_per_item=float(np.mean(secs)) if secs else None,
                                    load_s=meta.get("load_s"), unique_parameters=meta.get("unique_parameters")))

        # ---------------- Dim2 paired: A vs B->summary = min over all planned targets of the parent
        if "A" in runs[cfg] and "B" in runs[cfg]:
            ra, rb = runs[cfg]["A"], runs[cfg]["B"]
            per_ds = defaultdict(lambda: defaultdict(list))
            incomplete = defaultdict(int)
            for p in read_jsonl(IDX / "paired_parents.jsonl"):
                pid, ds = p["parent_id"], p["dataset"]
                if pid not in ra:
                    continue
                tids = p["all_target_ids"]
                tb = [rb.get(t) for t in tids]
                if any(t is None or t["score"] is None for t in tb):
                    incomplete[ds] += 1
                    continue
                g = G.get(gold["A"][pid]["gold"])
                grp = gold["A"][pid]["source_group_id"]
                b_sec = [t["sec"] for t in tb]
                per_ds[ds]["A"].append(dict(gold=g, score=ra[pid]["score"], sec=ra[pid]["sec"], group=grp))
                per_ds[ds]["B_min"].append(dict(gold=g, score=min(t["score"] for t in tb),
                                                sec=sum(b_sec) if None not in b_sec else None, group=grp))
            for ds in sorted(per_ds):
                for kind, rows in per_ds[ds].items():
                    out["dim2_paired"].append(dict(config=cfg, dataset=ds, input=kind,
                                                   parents_missing_targets=incomplete[ds], **quality(rows)))

        # ---------------- Dim4: error-type branches (type negatives + same-dataset Supported controls)
        for track, f in (("A", "error_summary_memberships.jsonl"), ("B", "error_sentence_memberships.jsonl")):
            if track not in runs[cfg]:
                continue
            res = runs[cfg][track]
            branches = defaultdict(list)
            for m in read_jsonl(IDX / f):
                if m["dataset"] in ERR_SETS + ["VeriGray"] and m["id"] in res:
                    g = gold[track][m["id"]]
                    branches[(m["dataset"], m["kind"], m["group"])].append(
                        dict(gold=G.get(g["gold"]), score=res[m["id"]]["score"], sec=res[m["id"]]["sec"],
                             group=g["source_group_id"]))
            for (ds, kind, group), rows in sorted(branches.items()):
                out["dim4_error"].append(dict(config=cfg, track=track, dataset=ds,
                                              role="auxiliary" if ds == "VeriGray" else "formal",
                                              kind=kind, group=group, **quality(rows)))

    dest = run_dir / "analysis"
    dest.mkdir(exist_ok=True)
    import csv
    for name, rows in out.items():
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(dest / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    main(sys.argv[1])

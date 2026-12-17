"""Pilot sample for the redundancy-ladder experiment (docs/LADDER_EXPERIMENT_PLAN_20261103_ZH.md).

Per dataset: N parent summaries (half Supported, half Unsupported at summary level) whose every sentence has a
reliable sentence-level gold, source <= MAX_D tokens (cl100k, from the track index) and 2-8 summary sentences.
Order: sha1(parent_id). Output: data/ladder_20261103/sample.jsonl, one record per parent with the source,
summary, query and the gold sentence targets (char offsets in the summary).
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACKS = ROOT / "data/annotation_tracks_v1_20261011"
DATASETS = ["RAGTruth-Summary", "UniSumEval", "TofuEval"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", type=int, default=40)
    ap.add_argument("--max-d", type=int, default=2048)
    ap.add_argument("--out", default="data/ladder_20261103/sample.jsonl")
    args = ap.parse_args()

    parents = {}
    with open(TRACKS / "indexes/paired_parents.jsonl") as f:
        for line in f:
            p = json.loads(line)
            if p["dataset"] in DATASETS and set(p["target_ids"]) == set(p["all_target_ids"]) \
                    and 2 <= p["target_count"] <= 8:
                parents[p["parent_id"]] = p

    sents = defaultdict(list)
    with open(TRACKS / "views/sentence_candidates.jsonl") as f:
        for line in f:
            if '"level": "sentence"' not in line[:4000] and '"level":"sentence"' not in line[:4000]:
                pass
            r = json.loads(line)
            if r["parent_id"] in parents and r["status"] == "eligible":
                sents[r["parent_id"]].append(r)

    by_ds = defaultdict(lambda: {"Supported": [], "Unsupported": []})
    for pid, p in parents.items():
        rows = sents.get(pid, [])
        if len(rows) != p["target_count"] or rows[0]["D_tokens"] > args.max_d:
            continue
        by_ds[p["dataset"]][p["gold"]].append(pid)

    out = []
    for ds in DATASETS:
        for gold in ["Supported", "Unsupported"]:
            pids = sorted(by_ds[ds][gold], key=lambda x: hashlib.sha1(x.encode()).hexdigest())
            for pid in pids[:args.per_dataset // 2]:
                rows = sorted(sents[pid], key=lambda r: r["start"])
                r0 = rows[0]
                out.append(dict(
                    parent_id=pid, dataset=ds, gold=gold, split=r0["split"],
                    source_group_id=r0["source_group_id"], sources=r0["sources"], summary=r0["summary"],
                    query=r0.get("query"), D_tokens=r0["D_tokens"], S_tokens=r0["S_tokens"],
                    targets=[dict(target_id=r["target_id"], start=r["start"], end=r["end"],
                                  text=r0["summary"][r["start"]:r["end"]], gold=r["gold"]) for r in rows]))
        print(ds, {g: len(v) for g, v in by_ds[ds].items()})
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    print(f"wrote {len(out)} parents to {path}")


if __name__ == "__main__":
    main()

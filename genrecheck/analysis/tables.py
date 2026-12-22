"""Collect finished verifier runs into the tables used by every analysis. The tables hold no text of the datasets.

  python -m genrecheck.analysis.tables --runs results/runs --out results/tables \
      --edited data/benchmark/padding.jsonl data/benchmark/moving.jsonl

A run is finished when its meta.json says that every item was written.
Outputs
  targets.csv.gz  one row per target: metadata, label, checkable flag and one score column per configuration
  batches.csv     one row per timed batch: configuration, genre|length level, attempted, succeeded, seconds
  edited.csv.gz   one row per edited item: base target, experiment, condition, and score and latency per configuration
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from genrecheck.common import read_jsonl

META = ["id", "dataset", "genre", "task", "generator", "source_cluster_id"]


def finished(run_dirs, data):
    """configuration -> directory of its finished run on the file; the first one counts"""
    runs = {}
    for base in map(Path, run_dirs):
        for path in sorted(base.glob(f"*/{Path(data).stem}/meta.json")):
            m = json.loads(path.read_text())
            if m.get("n_items") and m.get("n_written") == m["n_items"]:
                runs.setdefault(path.parts[-3], path.parent)
    return runs


def scores(run):
    return {x["id"]: x["score"] for x in read_jsonl(run / "scores.jsonl")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["results/runs"], help="run directories; the first finished run counts")
    ap.add_argument("--data", default="data/benchmark/natural.jsonl")
    ap.add_argument("--annotation", default="data/benchmark/annotation.jsonl")
    ap.add_argument("--edited", nargs="*", default=[], help="files written by genrecheck.edits")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "targets.csv.gz").exists():
        ap.error(f"{out} already holds tables")

    status = {a["id"]: a["status"] for a in read_jsonl(args.annotation)}
    targets = pd.DataFrame([{
        **{k: x.get(k) for k in META}, "src_tokens": x["ref_tokens"]["sources"], "src_bin": x["level"].split("|", 1)[1],
        "target_tokens": x["ref_tokens"]["summary"], "has_digit": int(bool(re.search(r"\d", x["summary"]))),
        "transcript": int("transcript" in x["source_forms"]), "faithful": int(bool(x["faithful"])),
        "noncheckable": int(status[x["id"]] == "no_facts")} for x in read_jsonl(args.data)])
    batches, runs = [], finished(args.runs, args.data)
    for config, run in runs.items():
        targets[config] = targets.id.map(scores(run)).astype(float)
        batches += [{"config": config, "level": b["metadata"]["src_bin"], "attempted": b["attempted_count"],
                     "succeeded": b["succeeded_count"], "elapsed_s": b["batch_elapsed_s"]}
                    for b in read_jsonl(run / "cost.jsonl")]
    targets.to_csv(out / "targets.csv.gz", index=False)
    pd.DataFrame(batches).to_csv(out / "batches.csv", index=False)
    print(len(targets), "targets;", len(runs), "finished configurations ->", out)

    parts = []
    for path in args.edited:
        items = pd.DataFrame([{"id": x["id"], "base_id": x["edit"]["base_id"], "experiment": Path(path).stem,
                               "condition": x["edit"]["condition"], "genre": x["genre"],
                               "src_tokens": x["ref_tokens"]["sources"]} for x in read_jsonl(path)])
        for config, run in finished(args.runs, path).items():
            latency = {i: 1000 * b["amortized_s_per_attempt"] for b in read_jsonl(run / "cost.jsonl")
                       for i in b["sample_ids"]}
            items[f"score:{config}"] = items.id.map(scores(run)).astype(float)
            items[f"latency:{config}"] = items.id.map(latency).astype(float)
        parts.append(items)
    if parts:
        edited = pd.concat(parts)
        edited.to_csv(out / "edited.csv.gz", index=False)
        print(len(edited), "edited items")


if __name__ == "__main__":
    main()

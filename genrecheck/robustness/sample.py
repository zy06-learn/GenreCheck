"""Samples of the checkable targets for the robustness runs: by default up to 50 of every genre x source-length level.

  python -m genrecheck.robustness.sample --out data/benchmark/sample.jsonl

Every level stays one timed batch, as in the main runs. Run the verifiers on the file with genrecheck.verifiers.run.
"""
import argparse
import json
import random
from collections import defaultdict

from genrecheck.common import read_jsonl

SEED = 20261213


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/benchmark/natural.jsonl")
    ap.add_argument("--annotation", default="data/benchmark/annotation.jsonl")
    ap.add_argument("--by", choices=["level", "genre"], default="level")
    ap.add_argument("--size", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    checkable = {a["id"] for a in read_jsonl(args.annotation) if a["status"] != "no_facts"}
    groups, order = defaultdict(list), {}
    for x in read_jsonl(args.data):
        order.setdefault(x["level"], len(order))
        if x["id"] in checkable:
            groups[x[args.by]].append(x)
    rng, sample = random.Random(SEED), []
    for key in sorted(groups):
        rows = groups[key]
        sample += rng.sample(rows, args.size) if len(rows) > args.size else rows
    sample.sort(key=lambda x: order[x["level"]])
    with open(args.out, "x", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in sample)
    print(len(sample), "targets in", len(groups), "groups")


if __name__ == "__main__":
    main()

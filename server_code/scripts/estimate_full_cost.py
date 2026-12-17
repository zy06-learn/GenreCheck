"""Rough wall-clock estimate for a full split run per config: smoke seconds/item per source bin x items per bin.

Smoke bins hold ~3 items (the >8K bin also gets the two longest items), so batching is barely used and long
items are over-represented: read the output as an order of magnitude for planning, not as a measurement.
Usage: python3 scripts/estimate_full_cost.py results/smoke_20261006 [test]
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "src")
from svb.common import ROOT, SRC_BINS, bin_of  # noqa: E402

root, split = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "test")
counts = Counter(bin_of(json.loads(l)["ref_tokens"]["sources"], SRC_BINS)
                 for l in open(ROOT / "data/benchmark_v1" / f"{split}.jsonl"))
print(f"{split} items per bin:", dict(counts))
rows = []
for d in sorted(root.glob("*/dev")):
    cost = {c["batch_id"]: c for c in map(json.loads, open(d / "cost.jsonl"))}
    if len(cost) < len(SRC_BINS):
        continue
    hours = sum(cost[b]["amortized_s_per_attempt"] * counts[b] for _, b in SRC_BINS) / 3600
    rows.append((hours, d.parent.name))
for hours, name in sorted(rows):
    print(f"{name:30} ~{hours:7.2f} h")
print(f"total ~{sum(h for h, _ in rows):.1f} h for {len(rows)} configs")

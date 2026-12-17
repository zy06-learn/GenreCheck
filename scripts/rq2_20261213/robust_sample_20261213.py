"""Stratified sample for the robustness runs (2026-12-13): latency repeatability and LLM prompt sensitivity.

Up to N targets (default 50) from every genre x length-bin cell of the analysis set (non-checkable targets excluded),
drawn with a fixed seed; the original `level` field is kept, so every cell is one timed batch exactly as in the main
runs. Writes the sample jsonl and its ids. Usage (project root):
  python3 scripts/robust_sample_20261213.py data/benchmark_v2/robust_sample_20261213.jsonl [N]
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path

OUT = Path(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 50
assert not OUT.exists(), OUT
DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
NONCHECK = Path("results/source_tracing_v51_20261116_full/noncheckable_targets.jsonl")
non = {json.loads(l)["sample_id"] for l in open(NONCHECK)}
cells = defaultdict(list)
for line in open(DATA, encoding="utf-8"):
    x = json.loads(line)
    if x["id"] in non:
        continue
    cells[x["level"]].append(line)
rnd = random.Random(20261213)
keep = []
for lev in sorted(cells):
    rows = cells[lev]
    keep += rnd.sample(rows, min(N, len(rows))) if len(rows) > N else rows
# keep the file order of the original (cells in file order), as the runner times each level in file order
order = {lev: i for i, lev in enumerate(dict.fromkeys(json.loads(l)["level"] for l in open(DATA, encoding="utf-8")))}
keep.sort(key=lambda l: order[json.loads(l)["level"]])
OUT.write_text("".join(keep), encoding="utf-8")
print(json.dumps({"cells": len(cells), "targets": len(keep), "N": N}))

"""Cross-genre sample for the second tracing run (2026-12-13): 100 targets per genre from the analysis set
(non-checkable excluded), fixed seed, always including the 80 targets of the human check (10 per genre).
Usage (project root): python3 scripts/tracing_xgenre_sample_20261213.py OUT_IDS.txt"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
out = Path(sys.argv[1]); assert not out.exists()
non = {json.loads(l)["sample_id"] for l in open("results/source_tracing_v51_20261116_full/noncheckable_targets.jsonl")}
kit = {v["id"] for v in json.load(open("results/human_kit_20261213/key.json")).values()}
by = defaultdict(list)
for l in open("data/benchmark_v2/natural_20261116.jsonl", encoding="utf-8"):
    x = json.loads(l)
    if x["id"] not in non:
        by[x["genre"]].append(x["id"])
rnd = random.Random(20261213); ids = []
for g in sorted(by):
    k = [i for i in by[g] if i in kit]
    rest = sorted(i for i in by[g] if i not in kit)
    ids += k + rnd.sample(rest, 100 - len(k))
out.write_text("\n".join(ids) + "\n")
print(len(ids), len(kit & set(ids)))

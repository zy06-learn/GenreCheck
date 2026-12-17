"""ready_v3 -> ready_v4: undo the doubled apostrophes ('' -> ') in Circumstantial-Inference sources.

The release CSV stores dialogue text SQL-escaped ("How''s"), while its summaries use single apostrophes.
Only sources referenced by circumstantial_inference targets are changed; arXiv LaTeX quotes are left alone.
ready_v3 is not modified. Run from the project root on the server.
"""
import hashlib, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "data/genre_expansion_20261114/ready_v3"
V4 = ROOT / "data/genre_expansion_20261114/ready_v4"
if V4.exists():
    sys.exit(f"refusing to overwrite {V4}")
V4.mkdir()

ci_sources = {json.loads(l)["source_id"] for l in open(V3 / "targets.jsonl")
              if json.loads(l)["dataset"] == "circumstantial_inference"}
other_sources = {json.loads(l)["source_id"] for l in open(V3 / "targets.jsonl")
                 if json.loads(l)["dataset"] != "circumstantial_inference"}
shared = ci_sources & other_sources
if shared:
    sys.exit(f"{len(shared)} sources are shared with other datasets; refusing to edit them")

changed = 0
with open(V4 / "sources.jsonl", "w") as f:
    for line in open(V3 / "sources.jsonl"):
        d = json.loads(line)
        if d["source_id"] in ci_sources and any("''" in doc for doc in d["documents"]):
            d["documents"] = [doc.replace("''", "'") for doc in d["documents"]]
            changed += 1
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
for name in ["targets.jsonl", "outputs.jsonl", "label_conflicts.jsonl"]:
    shutil.copy2(V3 / name, V4 / name)

m = json.loads((V3 / "manifest.json").read_text())
m["derived_from"] = "ready_v3"
m["normalization"] = {"circumstantial_inference_sources": "'' -> '", "sources_changed": changed}
m["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(V4.glob("*.jsonl"))}
(V4 / "manifest.json").write_text(json.dumps(m, indent=1))
print(json.dumps(m["normalization"]))

"""Export the targets excluded from the benchmark as non-checkable (decision of 2026-11-15).

A target is non-checkable when source tracing v4 split it into no atomic facts (status "no_facts"): list
numbers, headings, assistant preambles ("Sure!"), echoed instructions, sentence-split fragments. The list is
expanded through target_map, so every original target that shares an annotated input is listed. Read-only on
the run; downstream analyses drop these sample ids. Usage: python3 scripts/export_noncheckable_v4.py RUN_DIR OUT.jsonl
"""
import json
from pathlib import Path
import sqlite3
import sys

run, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists():
    raise SystemExit(f"{out} exists; refusing to overwrite")
db = sqlite3.connect(f"file:{run}/run.sqlite?mode=ro", uri=True)
plan = sqlite3.connect(f"file:{run}/plan.sqlite?mode=ro", uri=True)
excluded = {sid for (sid,) in db.execute(
    "SELECT sample_id FROM annotations WHERE json_extract(result, '$.status') = 'no_facts'")}
rows = []
for sid, annotation_id, release, label in plan.execute(
        "SELECT sample_id, annotation_id, release_id, native_label FROM target_map ORDER BY sample_id"):
    if annotation_id in excluded:
        text = json.loads(plan.execute("SELECT item_json FROM items WHERE sample_id=?",
                                       (annotation_id,)).fetchone()[0])["target_text"]
        rows.append({"sample_id": sid, "annotation_id": annotation_id, "release_id": release,
                     "native_label": label, "target_text": text, "reason": "no_facts"})
with out.open("x", encoding="utf-8") as stream:
    for row in rows:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
print(json.dumps({"annotated_no_facts": len(excluded), "excluded_targets": len(rows), "out": str(out)}))

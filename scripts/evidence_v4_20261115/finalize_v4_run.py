"""Write complete.json for a v4 run whose annotations finished before v4 records carried `release_id` and
`reference_status` (the 2026-11-15 pilot): the shared exporter stopped with a KeyError after all targets were
annotated. Read-only on run.sqlite and plan.sqlite; refuses to overwrite an existing complete.json.
Usage: PYTHONPATH=<v4 code dir> python finalize_v4_run.py RUN_DIR
"""
from collections import Counter, defaultdict
import json, sqlite3, sys
from pathlib import Path
import full_evidence_annotation as batch
import pilot_evidence_annotation as pilot

run_dir = Path(sys.argv[1])
db = sqlite3.connect(f"file:{run_dir}/run.sqlite?mode=ro", uri=True)
plan = sqlite3.connect(f"file:{run_dir}/plan.sqlite?mode=ro", uri=True)
release = dict(plan.execute("SELECT sample_id, release_id FROM items"))
manifest = json.loads((run_dir / "plan.complete.json").read_text())
statuses = defaultdict(Counter)
for sid, payload in db.execute("SELECT sample_id, result FROM annotations"):
    statuses[release[sid]][json.loads(payload)["status"]] += 1
total = sum(sum(c.values()) for c in statuses.values())
if total != manifest["unique_targets"]:
    raise SystemExit(f"Only {total} of {manifest['unique_targets']} targets are annotated")
paid, cost = db.execute("SELECT COUNT(*), COALESCE(SUM(charged),0) FROM requests WHERE status='complete'").fetchone()
pilot.write_new(run_dir / "complete.json", {"unique_targets": total, "paid_requests": paid, "metered_usd": cost,
                                            "status_by_release": statuses, "finalized_by": "finalize_v4_run.py"})
batch.log("complete", unique_targets=total, metered_usd=cost, finalized_by="finalize_v4_run.py")

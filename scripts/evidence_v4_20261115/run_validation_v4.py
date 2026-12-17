"""Run source tracing v4 on a validation plan (no D7 controls; the first two targets are the smoke set).
Usage: PYTHONPATH=<v4 code dir> python run_validation_v4.py RUN_DIR APPROVED_BUDGET_USD
"""
import json
from pathlib import Path
import sys

import full_evidence_annotation as batch
import source_tracing_v4 as v4

run_dir, budget = Path(sys.argv[1]), float(sys.argv[2])


def smoke(plan, previous):
    return {r[0] for r in plan.execute("SELECT sample_id FROM items ORDER BY sample_id LIMIT 2")}


def check(db, ids):
    for sid in ids:
        row = json.loads(db.execute("SELECT result FROM annotations WHERE sample_id=?", (sid,)).fetchone()[0])
        if row["status"] not in v4.STATUSES - {"unknown"} or row["malformed_groups"]:
            raise RuntimeError(f"Smoke target {sid} failed: {row['status']}, {row['malformed_groups']} malformed")


batch.run(run_dir, None, budget, annotate=v4.annotate, smoke_selector=smoke, protocol_files=(
    ("annotation_script_sha256", Path(v4.__file__)),
    ("prepare_script_sha256", Path(v4.v3.__file__)),
    ("relational_script_sha256", Path(v4.v3.source_units.__code__.co_filename)),
    ("input_adapter_sha256", Path(v4.v3.read_rows.__code__.co_filename)),
), summarize=v4.summarize, smoke_check=check)

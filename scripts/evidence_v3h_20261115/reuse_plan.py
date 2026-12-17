"""Reuse a frozen, unused retrieval plan under the current model configuration (2026-11-15, Haiku-only variant).

Retrieval and unit splitting do not depend on the annotation models, so the plan is copied unchanged; the new
manifest records the new models and script hash, plus the hash and path of the plan it was copied from.
Usage: PYTHONPATH=<code dir> python reuse_plan.py PREVIOUS_RUN_DIR NEW_RUN_DIR
"""
import json, shutil, sys
from pathlib import Path
import full_evidence_annotation as batch
import pilot_evidence_annotation as pilot
import unified_evidence_annotation_v3 as v3

previous, run_dir = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads((previous / "plan.complete.json").read_text())
original = previous / "plan.sqlite"
if batch.file_hash(original) != manifest["plan_sha256"]:
    raise ValueError("The previous plan changed after preparation")
for key, path in (("prepare_script_sha256", v3.__file__), ("relational_script_sha256", v3.source_units.__code__.co_filename),
                  ("input_adapter_sha256", v3.read_rows.__code__.co_filename)):
    if batch.file_hash(Path(path)) != manifest[key]:
        raise ValueError(f"{key} differs: retrieval code changed, prepare again")
run_dir.mkdir()
shutil.copyfile(original, run_dir / "plan.sqlite")
manifest.update(models=list(v3.MODELS), pilot_script_sha256=batch.file_hash(Path(pilot.__file__)),
                reused_retrieval_plan_sha256=manifest["plan_sha256"], reused_retrieval_plan_from=str(previous))
pilot.write_new(run_dir / "plan.complete.json", manifest)
print(json.dumps({"run_dir": str(run_dir), "models": manifest["models"], "unique_targets": manifest["unique_targets"]}))

"""Reuse a frozen, unused v3 retrieval plan for source tracing v4 (2026-11-15).

Source units, retrieval candidates and controls come from `unified_evidence_annotation_v3.py prepare`, which
v4 imports unchanged; every prepare-time file must be byte-identical to the one that made the plan.
Usage: PYTHONPATH=<code dir> python reuse_plan_v4.py PREVIOUS_RUN_DIR NEW_RUN_DIR
"""
import json, shutil, sys
from pathlib import Path
import full_evidence_annotation as batch
import pilot_evidence_annotation as pilot
import source_tracing_v4 as v4

previous, run_dir = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads((previous / "plan.complete.json").read_text())
original = previous / "plan.sqlite"
if batch.file_hash(original) != manifest["plan_sha256"]:
    raise ValueError("The previous plan changed after preparation")
for key, path in (("prepare_script_sha256", v4.v3.__file__),
                  ("relational_script_sha256", v4.v3.source_units.__code__.co_filename),
                  ("input_adapter_sha256", v4.v3.read_rows.__code__.co_filename)):
    if batch.file_hash(Path(path)) != manifest[key]:
        raise ValueError(f"{key} differs: prepare-time code changed, prepare again")
run_dir.mkdir()
shutil.copyfile(original, run_dir / "plan.sqlite")
manifest.update(models=list(v4.MODELS), protocol=v4.PROTOCOL,
                pilot_script_sha256=batch.file_hash(Path(pilot.__file__)),
                annotation_script_sha256=batch.file_hash(Path(v4.__file__)),
                reused_retrieval_plan_sha256=manifest["plan_sha256"], reused_retrieval_plan_from=str(previous))
pilot.write_new(run_dir / "plan.complete.json", manifest)
print(json.dumps({"run_dir": str(run_dir), "models": manifest["models"], "unique_targets": manifest["unique_targets"]}))

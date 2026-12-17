"""Reuse a frozen, unused retrieval plan under a new annotation configuration (2026-11-15).

Retrieval, unit splitting and control construction run only in `prepare`, so the plan is copied unchanged.
The current annotation script may differ from the one that prepared the plan only in annotation-time code:
every other top-level definition must be AST-identical, and the other prepare-time files byte-identical.
The new manifest records the new models and script hashes, plus the hash and path of the reused plan.
Usage: PYTHONPATH=<code dir> python reuse_plan.py PREVIOUS_RUN_DIR PREVIOUS_CODE_DIR NEW_RUN_DIR
"""
import ast, json, shutil, sys
from pathlib import Path
import full_evidence_annotation as batch
import pilot_evidence_annotation as pilot
import unified_evidence_annotation_v3 as v3

ANNOTATION_ONLY = {"__doc__", "MODELS", "FIND", "FIND_LEADS", "JUDGE", "JUDGE_TOKENS", "PROPOSE_TOKENS", "proposed",
                   "VERDICTS", "parse_verdict", "judge", "evaluate_group", "annotate", "control_group_matches",
                   "check_smoke", "summarize"}


def definitions(path):
    tree = ast.parse(Path(path).read_text())
    out = {"__doc__": ast.get_docstring(tree)}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets):
            out.update((t.id, ast.dump(node.value)) for t in node.targets)
        elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            out.setdefault("__other__", []).append(ast.dump(node))
    return out


previous, old_code, run_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
manifest = json.loads((previous / "plan.complete.json").read_text())
original, old_script = previous / "plan.sqlite", old_code / "unified_evidence_annotation_v3.py"
if batch.file_hash(original) != manifest["plan_sha256"]:
    raise ValueError("The previous plan changed after preparation")
if batch.file_hash(old_script) != manifest["prepare_script_sha256"]:
    raise ValueError("PREVIOUS_CODE_DIR is not the code that prepared this plan")
for key, path in (("relational_script_sha256", v3.source_units.__code__.co_filename),
                  ("input_adapter_sha256", v3.read_rows.__code__.co_filename)):
    if batch.file_hash(Path(path)) != manifest[key]:
        raise ValueError(f"{key} differs: retrieval code changed, prepare again")
old, new = definitions(old_script), definitions(v3.__file__)
changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
if set(changed) - ANNOTATION_ONLY:
    raise ValueError(f"Prepare-time code changed: {sorted(set(changed) - ANNOTATION_ONLY)}")
run_dir.mkdir()
shutil.copyfile(original, run_dir / "plan.sqlite")
manifest.update(models=list(v3.MODELS), protocol="unified-evidence-v3-single",
                pilot_script_sha256=batch.file_hash(Path(pilot.__file__)),
                prepare_script_sha256=batch.file_hash(Path(v3.__file__)),
                reused_retrieval_plan_sha256=manifest["plan_sha256"], reused_retrieval_plan_from=str(previous),
                reused_prepare_script_sha256=manifest["prepare_script_sha256"],
                annotation_code_changed=changed)
pilot.write_new(run_dir / "plan.complete.json", manifest)
print(json.dumps({"run_dir": str(run_dir), "models": manifest["models"], "changed": changed,
                  "unique_targets": manifest["unique_targets"]}))

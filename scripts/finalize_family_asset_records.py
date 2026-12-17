"""Verify prepared files and add RepC layout/combined map; never load models."""
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
run = root / "logs/model_families/20261006_v1"
done = json.loads((run / "DONE.json").read_text())
assert done["status"] == "complete"
checked = []
for asset in done["assets"]:
    assert asset["status"] == "verified"
    for record in asset["files"]:
        path = Path(record["prepared_path"])
        assert path.is_file(), str(path)
        assert path.stat().st_size == record["bytes"], str(path)
        checked.append(str(path))

old_map_path = root / "models/model_paths_20261006.json"
old_map = json.loads(old_map_path.read_text())
new_map = json.loads((run / "model_paths.json").read_text())
assert not set(old_map).intersection(new_map), "Refuse overlapping asset IDs"
for asset_id, record in old_map.items():
    assert Path(record["path"]).exists(), asset_id
combined = dict(old_map, **new_map)
combined_path = root / "models/model_paths_with_families_20261006.json"
content = json.dumps(combined, ensure_ascii=False, indent=2) + "\n"
if combined_path.exists():
    assert combined_path.read_text() == content, "Refuse replacing different map"
else:
    combined_path.write_text(content)

src = Path(new_map["RefChecker-RepC-classifiers"]["path"])
dst = root / "models/external/refchecker_repc"
layout = []

def link(source, target):
    assert source.is_file(), str(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(target):
        assert target.resolve() == source.resolve(), str(target)
    else:
        target.symlink_to(source)
    assert target.is_file(), str(target)
    layout.append(dict(path=str(target), target=str(source), bytes=target.stat().st_size))

for kind, number in [("nn", 2000), ("svm", 1000)]:
    for layer in range(32):
        name = f"{kind}_anli_n{number}_l{layer}"
        link(src / kind / name, dst / kind / name)
        link(src / kind / name, dst / kind / "upload" / name)
    name = f"ensemble_mlp_{kind}_{number}_anli_n{number}_l0"
    link(src / name, dst / name)
factcc = root / "code/methods/salesforce__factCC"
assert (factcc / ".git").exists()
summary = dict(
    date="2026-10-06", scope="files/symlinks/metadata only; no imports of model frameworks",
    new_assets=len(new_map), new_files_checked=len(checked),
    verified_bytes=done["verified_bytes"],
    old_asset_directories_checked=len(old_map), total_asset_map_entries=len(combined),
    old_asset_hashes="not repeated; retain prior verification records",
    combined_map=str(combined_path), original_map_preserved=str(old_map_path),
    repc_classifier_dir=str(dst), repc_symlinks=layout,
    factcc_code_path=str(factcc), model_loading="not_run", evaluation="not_run",
)
(run / "FINAL_VERIFICATION.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k != "repc_symlinks"}, ensure_ascii=False))

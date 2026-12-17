"""Prepare pinned public assets without importing torch or running inference."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def verify(path, expected):
    if not path.is_file() or path.stat().st_size != expected["size"]:
        raise ValueError("Missing file or byte-count mismatch: " + str(path))
    sha256 = hashlib.sha256()
    blob = hashlib.sha1()
    blob.update(("blob " + str(expected["size"]) + "\0").encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha256.update(block)
            blob.update(block)
    lfs = expected.get("lfs", {}).get("sha256")
    actual = sha256.hexdigest() if lfs else blob.hexdigest()
    reference = lfs or expected["blobId"]
    if actual != reference:
        raise ValueError("Content hash mismatch: " + str(path))
    return {"bytes": expected["size"], "sha256": sha256.hexdigest(),
            "upstream_hash": reference, "hash_kind": "sha256" if lfs else "git_blob_sha1"}


def existing_file(asset, spec, manifest, new_cache):
    filename = spec["rfilename"]
    cache_id = "models--" + asset["repo_id"].replace("/", "--")
    roots = [new_cache] + [Path(p) for p in manifest["cache_roots"]]
    digest = spec.get("lfs", {}).get("sha256") or spec["blobId"]
    for cache in roots:
        for candidate in [cache / cache_id / "snapshots" / asset["revision"] / filename,
                          cache / cache_id / "blobs" / digest]:
            if candidate.is_file() and candidate.stat().st_size == spec["size"]:
                return candidate.resolve()
        # Legacy repository aliases can share byte-identical Hub objects.
        for candidate in cache.glob("models--*/blobs/" + digest):
            if candidate.is_file() and candidate.stat().st_size == spec["size"]:
                return candidate.resolve()
    special = manifest.get("special_existing_files", {}).get(filename)
    if special:
        path = Path(special)
        if path.is_file() and path.stat().st_size == spec["size"]:
            return path
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--hf-python", required=True)
    args = parser.parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    root = Path(manifest["remote_root"]).resolve()
    assert root.is_dir() and manifest["download_api_models"] is False
    run = Path(args.run_dir).resolve()
    assert run.is_relative_to(root)
    run.mkdir(parents=True, exist_ok=True)
    models = root / "models"
    models.mkdir(exist_ok=True)
    lock = (models / "asset-preparation.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cache = models / "hub"
    cache.mkdir(exist_ok=True)
    if shutil.disk_usage(models).free < manifest["total_selected_bytes"] + 5 * 10**9:
        raise RuntimeError("Insufficient free disk for selected assets")
    state = {"status": "running", "pid": os.getpid(), "started_unix": time.time(),
             "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
             "python": sys.version, "hf_cli_python": args.hf_python, "assets": [],
             "scope": "File preparation and hash verification only; no inference"}
    (run / "pid").write_text(str(os.getpid()) + "\n")
    write_json(run / "status.json", state)
    paths = {}
    env = dict(os.environ)
    env.update({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_ENDPOINT": "https://huggingface.co", "HF_HUB_DOWNLOAD_TIMEOUT": "60",
                "HF_HUB_ETAG_TIMEOUT": "30", "HF_HUB_OFFLINE": "0"})
    try:
        for asset in manifest["assets"]:
            print("PREPARING", asset["id"], asset["revision"], flush=True)
            record = {"id": asset["id"], "repo_id": asset["repo_id"],
                      "revision": asset["revision"], "status": "running", "files": []}
            state["assets"].append(record)
            write_json(run / "status.json", state)
            directory = models / "prepared" / asset["repo_id"].replace("/", "__") / asset["revision"]
            directory.mkdir(parents=True, exist_ok=True)
            found = {}
            missing = []
            for spec in asset["files"]:
                previous = existing_file(asset, spec, manifest, cache)
                if previous is None:
                    missing.append(spec["rfilename"])
                else:
                    found[spec["rfilename"]] = previous
            if missing:
                command = [args.hf_python, "-m", "huggingface_hub.cli.hf", "download", asset["repo_id"], *missing,
                           "--revision", asset["revision"], "--cache-dir", str(cache),
                           "--max-workers", "3"]
                record["download_command"] = command
                record["download_started_unix"] = time.time()
                write_json(run / "status.json", state)
                print("DOWNLOADING", asset["id"], len(missing), "files", flush=True)
                with (run / (asset["id"] + ".download.log")).open("a") as log:
                    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   check=True)
                for filename in missing:
                    found[filename] = (cache / ("models--" + asset["repo_id"].replace("/", "--"))
                                       / "snapshots" / asset["revision"] / filename).resolve()
            for spec in asset["files"]:
                filename = spec["rfilename"]
                source = found[filename]
                checked = verify(source, spec)
                target = directory / filename
                if target.exists() or target.is_symlink():
                    verify(target, spec)  # Never replace an existing prepared file.
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.symlink_to(source)
                record["files"].append({"filename": filename, "prepared_path": str(target),
                                        "resolved_path": str(target.resolve()),
                                        "origin": "downloaded_or_resumed" if filename in missing else "reused_cache",
                                        **checked})
            record.update({"status": "verified", "prepared_path": str(directory),
                           "verified_unix": time.time()})
            paths[asset["id"]] = {"repo_id": asset["repo_id"], "revision": asset["revision"],
                                   "path": str(directory), "kind": asset["kind"]}
            write_json(run / "model_paths.json", paths)
            write_json(run / "status.json", state)
            print("VERIFIED", asset["id"], "files", len(record["files"]), flush=True)
        state.update({"status": "complete", "finished_unix": time.time(),
                      "verified_assets": len(state["assets"]),
                      "verified_bytes": sum(f["bytes"] for a in state["assets"] for f in a["files"])})
        write_json(run / "status.json", state)
        write_json(run / "DONE.json", state)
        write_json(models / "model_family_paths_20261006.json", paths)
        print("ASSET_PREPARATION_COMPLETE", state["verified_assets"], flush=True)
    except Exception as error:
        state.update({"status": "failed", "error": str(error), "finished_unix": time.time()})
        write_json(run / "status.json", state)
        write_json(run / "FAILED.json", state)
        raise


if __name__ == "__main__":
    main()

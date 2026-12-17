"""Prepare pinned dataset repos/files, method code and QAFactEval components.

Download and verification only: no package installation, no import of method code,
no inference. Files with an expected SHA-256 (from the local dataset audit) must match
byte-for-byte; files without one record their first-seen SHA-256. Re-running skips
items that already verify. Per-item failures are recorded and the run continues.
"""

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd, cwd=None, log=None):
    out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if log:
        log.write("$ " + " ".join(cmd) + "\n" + out.stdout + out.stderr + "\n")
        log.flush()
    if out.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({out.returncode}): {out.stderr.strip()[-400:]}")
    return out.stdout.strip()


def check(path, spec):
    if not path.is_file():
        raise ValueError("missing " + str(path))
    got = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    if spec.get("bytes") is not None and got["bytes"] != spec["bytes"]:
        raise ValueError(f"byte mismatch {path}: {got['bytes']} != {spec['bytes']}")
    if spec.get("sha256") and got["sha256"] != spec["sha256"]:
        raise ValueError(f"sha256 mismatch {path}")
    return got


def prepare_repo(root, item, log):
    dest = root / item["dest"]
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".partial")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--quiet", item["url"], str(tmp)], log=log)
        run(["git", "-C", str(tmp), "checkout", "--quiet", "--detach", item["commit"]], log=log)
        tmp.rename(dest)
    head = run(["git", "-C", str(dest), "rev-parse", "HEAD"])
    if head != item["commit"]:
        raise ValueError(f"HEAD {head} != pinned {item['commit']} in {dest}")
    dirty = run(["git", "-C", str(dest), "status", "--porcelain"])
    verified = [{"path": v["path"], **check(dest / v["path"], v)} for v in item.get("verify_files", [])]
    tracked = run(["git", "-C", str(dest), "ls-files"]).splitlines()
    size = sum((dest / p).stat().st_size for p in tracked if (dest / p).is_file())
    return {"path": str(dest), "head": head, "worktree_clean": dirty == "", "tracked_files": len(tracked),
            "tracked_bytes": size, "verified_files": verified}


def header_filename(url, log):
    headers = run(["curl", "-sSL", "--max-time", "60", "-r", "0-0", "-D", "-", "-o", "/dev/null", url], log=log)
    names = re.findall(r'filename="?([^";\r\n]+)"?', headers, flags=re.I)
    if not names:
        raise ValueError("no filename in Content-Disposition for " + url)
    return names[-1].strip()


def prepare_file(root, item, log):
    dest = root / item["dest"]
    if item.get("dest_from_header"):
        dest = dest / header_filename(item["url"], log)
    if dest.is_file():
        try:
            got = check(dest, item)
            return {"path": str(dest), "origin": "already_verified", **got,
                    "expected_sha256": item.get("sha256")}
        except ValueError:
            dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    run(["curl", "-fsSL", "--retry", "6", "--retry-delay", "5", "--retry-all-errors",
         "--connect-timeout", "30", "-o", str(tmp), item["url"]], log=log)
    got = check(tmp, item)
    tmp.rename(dest)
    return {"path": str(dest), "origin": "downloaded", **got, "expected_sha256": item.get("sha256"),
            "hash_status": "matched_audit" if item.get("sha256") else "first_seen_unpinned_upstream"}


def extract(root, item, log):
    archive, dest = root / item["archive"], root / item["dest"]
    marker = dest / (".extracted_" + archive.name)
    if marker.is_file():
        return {"archive": str(archive), "dest": str(dest), "origin": "already_extracted"}
    dest.mkdir(parents=True, exist_ok=True)
    if item["format"] == "zip":
        run(["unzip", "-q", "-o", str(archive), "-d", str(dest)], log=log)
    else:
        run(["tar", "-xzf", str(archive), "-C", str(dest)], log=log)
    marker.write_text(sha256(archive) + "\n")
    return {"archive": str(archive), "dest": str(dest), "origin": "extracted"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    manifest_path = Path(args.manifest).resolve()
    cfg = json.loads(manifest_path.read_text())
    root = Path(cfg["remote_root"]).resolve()
    rundir = Path(args.run_dir).resolve()
    rundir.mkdir(parents=True, exist_ok=True)
    lock = (root / "data" / "asset-preparation.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {"status": "running", "started_unix": time.time(),
             "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
             "scope": "download and hash verification only; no install, no inference",
             "repos": [], "files": [], "extract": []}
    log = (rundir / "commands.log").open("a")
    failures = 0
    for kind, items, fn in (("repos", cfg["repos"], prepare_repo), ("files", cfg["files"], prepare_file),
                            ("extract", cfg.get("extract", []), extract)):
        for item in items:
            rec = {"id": item.get("id") or item.get("archive")}
            try:
                rec.update(status="verified", **fn(root, item, log))
            except Exception as error:  # record and continue; rerun resumes
                failures += 1
                rec.update(status="failed", error=str(error))
            state[kind].append(rec)
            print(kind.upper(), rec["id"], rec["status"], rec.get("error", ""), flush=True)
            write_json(rundir / "status.json", state)
    state.update(status="complete" if failures == 0 else "complete_with_failures", failures=failures,
                 finished_unix=time.time())
    write_json(rundir / "status.json", state)
    write_json(rundir / ("DONE.json" if failures == 0 else "INCOMPLETE.json"), state)
    write_json(root / "data" / "data_code_assets_20261006.json", state)
    print("DATA_CODE_PREPARATION", state["status"], "failures", failures, flush=True)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()

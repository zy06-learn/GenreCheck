"""Fetch public annotation releases into a new registry directory; never alter old assets.

Uses only the standard library. Revisions, sizes and SHA-256 hashes are recorded.
No model loading, inference, label conversion, authentication or gated access.
"""
import concurrent.futures
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(sys.argv[1])
HEADERS = {"User-Agent": "summarization-factuality-registry/20261008"}


def read_url(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
        return r.read()


def metadata(name, url):
    target = ROOT / "metadata" / (name.replace("/", "__") + ".json")
    if target.exists():
        return json.loads(target.read_text())
    obj = json.loads(read_url(url))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    return obj


def hf(repo):
    info = metadata("hf__" + repo, "https://huggingface.co/api/datasets/" + repo)
    rev = info["sha"]
    tree = metadata("hf_tree__" + repo,
                    f"https://huggingface.co/api/datasets/{repo}/tree/{rev}?recursive=true")
    out = []
    for f in tree:
        if f["type"] != "file" or not f["path"].endswith((".parquet", ".json", ".jsonl", ".csv", ".md", ".yaml", ".txt")):
            continue
        out.append(dict(dataset=repo, revision=rev, relative_path=f"raw/hf/{repo.replace('/', '__')}/{rev}/{f['path']}",
                        url=f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{f['path']}",
                        expected_bytes=f.get("size"), expected_sha256=f.get("lfs", {}).get("oid")))
    return out


def github(repo, predicate):
    info = metadata("github__" + repo, f"https://api.github.com/repos/{repo}/commits/HEAD")
    rev = info["sha"]
    tree = metadata("github_tree__" + repo, f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1")
    return [dict(dataset=repo, revision=rev,
                 relative_path=f"raw/github/{repo.replace('/', '__')}/{rev}/{f['path']}",
                 url=f"https://raw.githubusercontent.com/{repo}/{rev}/{f['path']}", expected_bytes=f.get("size"))
            for f in tree["tree"] if f["type"] == "blob" and predicate(f["path"])]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def download(item):
    target = ROOT / item["relative_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    result = dict(item)
    try:
        if not target.exists():
            part = target.with_suffix(target.suffix + ".part")
            # Only this task's incomplete files are retried. Original assets are never touched.
            for attempt in range(3):
                try:
                    h = hashlib.sha256()
                    n = 0
                    with urllib.request.urlopen(urllib.request.Request(item["url"], headers=HEADERS), timeout=90) as r, part.open("wb") as f:
                        for b in iter(lambda: r.read(4 * 1024 * 1024), b""):
                            if n == 0 and (b.startswith(b"version https://git-lfs.github.com/spec/v1") or b.lstrip().lower().startswith((b"<!doctype html", b"<html"))):
                                raise ValueError("LFS pointer or HTML returned instead of a data file")
                            n += len(b)
                            if n > 1024 ** 3:
                                raise ValueError("File exceeds 1 GiB acquisition bound")
                            h.update(b)
                            f.write(b)
                    if item.get("expected_bytes") is not None and n != item["expected_bytes"]:
                        raise ValueError(f"size mismatch: {n} != {item['expected_bytes']}")
                    if item.get("expected_sha256") and h.hexdigest() != item["expected_sha256"]:
                        raise ValueError("SHA-256 differs from publisher metadata")
                    os.replace(part, target)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2)
            state = "downloaded"
        else:
            state = "verified_existing"
        digest = sha(target)
        if item.get("expected_bytes") is not None and target.stat().st_size != item["expected_bytes"]:
            raise ValueError("existing file size mismatch")
        if item.get("expected_sha256") and digest != item["expected_sha256"]:
            raise ValueError("existing SHA mismatch")
        result.update(status=state, bytes=target.stat().st_size, sha256=digest, path=str(target))
    except Exception as e:
        result.update(status="failed", error=str(e))
    print(json.dumps({k: result[k] for k in ["dataset", "relative_path", "status", "bytes", "error"] if k in result}), flush=True)
    return result


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    plans = []
    errors = []
    for repo in ["achandlr/FactualConsistencyScoresTextSummarization", "nkwbtb/SummaCoz", "KenLuo/TreatFact"]:
        try:
            plans += hf(repo)
        except Exception as e:
            errors.append(dict(dataset=repo, stage="metadata", error=str(e)))
    repo_specs = [
        ("microsoft/DeFacto", lambda p: p.startswith("data/") or p in ["README.md", "LICENSE", "data_loader.py"]),
        ("W4ngatang/qags", lambda p: p.startswith("data/mturk_") or p == "README.md"),
        ("artidoro/frank", lambda p: p.startswith("data/") or p in ["README.md", "LICENSE"]),
        ("google-research-datasets/xsum_hallucination_annotations", lambda p: p.endswith((".csv", ".md")) or p == "LICENSE"),
        ("google-research/true", lambda p: p in ["README.md", "LICENSE", "src/download_datasets.py"]),
        ("tingofurro/summac", lambda p: p in ["README.md", "LICENSE", "summac/benchmark.py"]),
        ("salesforce/factCC", lambda p: p in ["README.md", "LICENSE"]),
        ("hddbang/PolyTope", lambda p: p.startswith("outputs_with_human_annotation/") or p in ["README.md", "LICENSE"]),
    ]
    for repo, predicate in repo_specs:
        try:
            plans += github(repo, predicate)
        except Exception as e:
            errors.append(dict(dataset=repo, stage="metadata", error=str(e)))
    rev = "4feae599c5bc00cb8254ff5035e5d8ea917bda90"
    plans += [dict(dataset="FineSumFact-Machine", revision=rev,
                   relative_path=f"raw/github/DISL-Lab__FineSumFact/{rev}/dataset/machine_label_train.json",
                   url=f"https://media.githubusercontent.com/media/DISL-Lab/FineSumFact/{rev}/dataset/machine_label_train.json",
                   expected_bytes=640884130, expected_sha256="3ab661a23db409c26695b5b4bcc7ef370164586cfb2a735c386bf60ff76e2924"),
              dict(dataset="FactCC-human", revision="official_gcs_object_at_20261008",
                   relative_path="raw/official/FactCC/unpaired_annotated_data.tar.gz",
                   url="https://storage.googleapis.com/sfr-factcc-data-research/unpaired_annotated_data.tar.gz"),
              dict(dataset="CoGenSumm", revision="official_release_v1.0",
                   relative_path="raw/official/CoGenSumm/summary-correctness-v1.0.zip",
                   url="https://tudatalib.ulb.tu-darmstadt.de/bitstream/handle/tudatalib/2002/summary-correctness-v1.0.zip?sequence=3&isAllowed=y")]
    size = sum(x.get("expected_bytes", 0) or 0 for x in plans)
    if size > 1536 * 1024 ** 2:
        raise ValueError(f"Planned known size exceeds 1.5 GiB: {size}")
    (ROOT / "acquisition_plan.json").write_text(json.dumps(dict(files=plans, metadata_errors=errors, known_bytes=size), indent=2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(download, plans))
    manifest = dict(checked_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), files=results, metadata_errors=errors)
    (ROOT / "acquisition_manifest.json").write_text(json.dumps(manifest, indent=2))
    (ROOT / "ACQUISITION_DONE.json").write_text(json.dumps(dict(success=sum(r["status"] != "failed" for r in results),
        failed=sum(r["status"] == "failed" for r in results), bytes=sum(r.get("bytes", 0) for r in results), metadata_errors=errors), indent=2))


if __name__ == "__main__":
    main()

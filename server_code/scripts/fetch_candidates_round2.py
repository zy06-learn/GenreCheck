"""Round 2 of candidate downloads (2026-10-08): more convertible datasets, adjacent grounded-generation sets,
and the source corpora needed to restore Koh22 / LCFO documents. Same layout and manifest style as
fetch_candidates_20261007.py; results go to data/candidates_20261007/ with MANIFEST_round2.json.
"""
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("CAND_ROOT", "~/projects/summary-verification-benchmark/data/candidates_20261007"))
REPOS = ["ZhangShiyue/extractive_is_not_faithful", "chaitanyamalaviya/ExpertQA", "ryokamoi/wice", "nyu-mll/SQuALITY"]
LFS = {"DISL-Lab/FineSumFact": ("4feae599c5bc00cb8254ff5035e5d8ea917bda90",
                                ["dataset/human_label_test.json", "dataset/human_label_train.json"])}
HF_ALL = ["Salesforce/summexecedit", "Ding-Qiang/veri-gray", "rungalileo/ragbench", "PatronusAI/HaluBench",
          "kmfoda/booksum"]
HF_PARQUET = {"launch/gov_report": "plain_text"}  # parquet conversion of a script dataset
DIRECT = {"cohan_arxiv/arxiv-dataset.zip":
          "https://archive.org/download/armancohan-long-summarization-paper-code/arxiv-dataset.zip"}


def fetch(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        r = subprocess.run(["curl", "-sSL", "--fail", "-C", "-", "-m", "7200", "-o", str(dest), url])
        if r.returncode == 0:
            return dest
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def api(url):
    for attempt in range(6):
        try:
            return json.load(urllib.request.urlopen(url, timeout=120))
        except Exception:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(url)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def record(p):
    return {"bytes": Path(p).stat().st_size, "sha256": sha256(p)}


manifest = {"repos": {}, "lfs": {}, "hf": {}, "hf_parquet": {}, "direct": {}}
for repo in REPOS:
    d = ROOT / "repos" / repo.replace("/", "__")
    if not d.exists():
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", f"https://github.com/{repo}.git", str(d)], check=True)
    manifest["repos"][repo] = {"commit": subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"],
                                                        capture_output=True, text=True).stdout.strip()}
for repo, (commit, files) in LFS.items():
    d = ROOT / "repos" / repo.replace("/", "__")
    for f in files:  # replace git-lfs pointer files with the real content at the pinned commit
        (d / f).unlink(missing_ok=True)  # otherwise curl -C - "resumes" after the 134-byte pointer
        fetch(f"https://media.githubusercontent.com/media/{repo}/{commit}/{f}", d / f)
        manifest["lfs"][f"{repo}/{f}"] = {"commit": commit, **record(d / f)}
for repo in HF_ALL:
    info = api(f"https://huggingface.co/api/datasets/{repo}")
    rev = info["sha"]
    d = ROOT / "hf" / repo.replace("/", "__") / rev
    manifest["hf"][repo] = {"revision": rev, "files": {}}
    for s in info["siblings"]:
        f = s["rfilename"]
        if f.startswith(".git"):
            continue
        p = d / f
        if not p.exists():
            fetch(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{f}", p)
        manifest["hf"][repo]["files"][f] = record(p)
for repo, config in HF_PARQUET.items():
    urls = api(f"https://huggingface.co/api/datasets/{repo}/parquet")[config]
    d = ROOT / "hf_parquet" / repo.replace("/", "__") / config
    manifest["hf_parquet"][repo] = {"config": config, "files": {}}
    for split, files in urls.items():
        for u in files:
            p = d / split / u.rsplit("/", 1)[1]
            if not p.exists():
                fetch(u, p)
            manifest["hf_parquet"][repo]["files"][f"{split}/{p.name}"] = record(p)
for name, url in DIRECT.items():
    p = ROOT / "direct" / name
    if not p.exists():
        fetch(url, p)
    manifest["direct"][name] = {"url": url, **record(p)}
(ROOT / "MANIFEST_round2.json").write_text(json.dumps(manifest, indent=1))
print("done", {k: len(v) for k, v in manifest.items()})

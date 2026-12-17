"""Fetch public, non-gated candidate datasets that can be converted to summary-level binary faithfulness.

Git repos are shallow-cloned at their current default-branch HEAD (commit recorded); HF dataset files are
downloaded at the current revision (sha recorded). Everything lands in data/candidates_20261007/ and a
manifest with commit / revision / sha256 per file is written there. Frozen benchmark_v1 is not touched.
"""
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("CAND_ROOT", "~/projects/summary-verification-benchmark/data/candidates_20261007"))
REPOS = ["megagonlabs/Hallucination_MDS", "DISL-Lab/MSumBench", "DISL-Lab/FineSumFact", "melaniesubbiah/storysumm",
         "vectara/FaithBench", "Tiiiger/benchmark_llm_summarization",
         "huankoh/How-Far-are-We-from-Robust-Long-Abstractive-Summarization", "jbshp/LongDocFACTScore",
         "Liyan06/AggreFact", "kite99520/DialSummEval", "salesforce/factualNLG", "RUCAIBox/HaluEval"]
HF = {"facebook/LCFO": ["data/source_data.parquet", "data/summarization_eval.parquet", "README.md"],
      "r-three/fib": ["test.jsonl", "README.md"],
      "salesforce/summedits": ["summedits.json", "README.md"]}


def fetch(url, dest=None):
    """GET with retries (the local LibreSSL build drops TLS sessions now and then)."""
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "svb"}), timeout=120) as r:
                data = r.read()
            if dest:
                Path(dest).parent.mkdir(parents=True, exist_ok=True)
                Path(dest).write_bytes(data)
            return data
        except Exception:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


manifest = {"repos": {}, "hf": {}}
for repo in REPOS:
    d = ROOT / "repos" / repo.replace("/", "__")
    if not d.exists():
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", f"https://github.com/{repo}.git", str(d)], check=True)
    head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest["repos"][repo] = {"commit": head, "path": str(d)}
for repo, files in HF.items():
    rev = json.loads(fetch(f"https://huggingface.co/api/datasets/{repo}"))["sha"]
    d = ROOT / "hf" / repo.replace("/", "__") / rev
    manifest["hf"][repo] = {"revision": rev, "files": {}}
    for f in files:
        p = d / f
        if not p.exists():
            fetch(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{f}", p)
        manifest["hf"][repo]["files"][f] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
(ROOT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: {r: (v.get("commit") or v.get("revision")) for r, v in m.items()} for k, m in manifest.items()}, indent=1))

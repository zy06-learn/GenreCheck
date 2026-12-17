"""Fetch MQAG code and weights at the revisions pinned in docs/verifier_selection_20261006.

Weights go to models/prepared/<org>__<name>/<rev>/ like the other assets; a sha256 manifest is
written to models/mqag_assets_20261006.json. Code goes to code/methods/<org>__<repo>.
"""
import hashlib
import json
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path("~/projects/summary-verification-benchmark")
WEIGHTS = {
    "potsawee/t5-large-generation-race-QuestionAnswer": "8e0d0960944f3b64633fb04e580f49f4e4cbc67d",
    "potsawee/t5-large-generation-squad-QuestionAnswer": "08bd3086b3327b2f1b760a4e371e2b921202ef93",
    "potsawee/t5-large-generation-race-Distractor": "f07a3fc2bc29b892ef0934ece487edfa41dd68c5",
    "potsawee/longformer-large-4096-answering-race": "0ec8ca0f31a8ad484047f4881b0f279aa25bad86",
}
CODE = {
    "potsawee/mqag0": "f41d8282d86a9ea9ad5873bb60584c36b3218951",
    "potsawee/selfcheckgpt": "19b492a2a380931bf1ed0ca94a9565c9aa7b03e1",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


manifest = {"weights": {}, "code": {}}
for repo, rev in WEIGHTS.items():
    target = ROOT / "models/prepared" / repo.replace("/", "__") / rev
    snapshot_download(repo, revision=rev, local_dir=target)
    files = sorted(p for p in target.rglob("*") if p.is_file() and ".cache" not in p.parts)
    manifest["weights"][repo] = {"revision": rev, "path": str(target),
                                 "files": {str(p.relative_to(target)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                                           for p in files}}
for repo, rev in CODE.items():
    target = ROOT / "code/methods" / repo.replace("/", "__")
    if not target.exists():
        subprocess.run(["git", "clone", "--quiet", f"https://github.com/{repo}.git", str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--quiet", rev], check=True)
    head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    assert head == rev, (repo, head)
    manifest["code"][repo] = {"revision": head, "path": str(target)}
(ROOT / "models/mqag_assets_20261006.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: list(v) for k, v in manifest.items()}, indent=1))

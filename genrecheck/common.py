"""Paths, length bins and input loading shared by the whole package."""
import glob
import json
import os
from pathlib import Path

# Project root: holds data/, models/, third_party/ and results/. Defaults to the repository root.
ROOT = Path(os.environ.get("GENRECHECK_ROOT", Path(__file__).resolve().parents[1]))
INF = float("inf")
GENRES = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]
# Length bins of the source and of the target, in cl100k reference tokens.
SRC_BINS = [(512, "<=512"), (1024, "512-1K"), (2048, "1-2K"), (4096, "2-4K"), (8192, "4-8K"), (INF, ">8K")]
SUM_BINS = [(64, "<=64"), (128, "64-128"), (256, "128-256"), (INF, ">256")]


def bin_of(x, bins):
    return next(name for edge, name in bins if x <= edge)


def model_dir(repo, rev=None):
    """Local snapshot of a Hugging Face repository: models/<org>__<name>/<revision>/."""
    dirs = [d for d in glob.glob(str(ROOT / "models" / repo.replace("/", "__") / (rev or "*"))) if os.path.isdir(d)]
    if len(dirs) != 1:
        raise ValueError(f"{repo}: expected exactly one local snapshot, found {dirs}; run scripts/download_assets.py")
    return dirs[0]


def code_dir(name):
    """Checkout of a verifier's official code: third_party/<org>__<name>/."""
    return str(ROOT / "third_party" / name)


def join_sources(sources):
    """Every verifier sees the same text: sources in release order, blank line between documents."""
    return "\n\n".join(sources)


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_units(path):
    """source id -> its sentences in reading order"""
    return {r["source_id"]: r["units"] for r in read_jsonl(path)}


def load_input(path):
    """Verifier input. `level` (genre|source-length bin) is the key of the timed batches."""
    items = []
    for r in read_jsonl(path):
        r["source"] = join_sources(r["sources"])
        r["src_bin"] = r["level"]
        r["sum_bin"] = bin_of(r["ref_tokens"]["summary"], SUM_BINS)
        items.append(r)
    return items

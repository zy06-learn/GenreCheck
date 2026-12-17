"""Shared harness pieces: paths, benchmark items, length bins, token counting, memory snapshots."""
import glob
import hashlib
import json
import os
import resource
from pathlib import Path

ROOT = Path(os.environ.get("SVB_ROOT", "~/projects/summary-verification-benchmark"))
INF = float("inf")
# Analysis bins (protocol section 0.1): pure-source and summary reference tokens (cl100k).
SRC_BINS = [(512, "<=512"), (1024, "512-1K"), (2048, "1-2K"), (4096, "2-4K"), (8192, "4-8K"), (INF, ">8K")]
SUM_BINS = [(64, "<=64"), (128, "64-128"), (256, "128-256"), (INF, ">256")]


def bin_of(x, bins):
    return next(name for edge, name in bins if x <= edge)


def model_dir(repo, rev=None):
    """Local snapshot of a prepared HF repo: models/prepared/<org>__<name>/<rev>/."""
    dirs = [d for d in glob.glob(str(ROOT / "models/prepared" / repo.replace("/", "__") / (rev or "*")))
            if os.path.isdir(d)]
    if len(dirs) != 1:
        raise ValueError(f"{repo}: expected exactly one prepared revision, found {dirs}")
    return dirs[0]


def code_dir(name):
    return str(ROOT / "code/methods" / name)


def join_sources(sources):
    """Every verifier sees the same text: sources in release order, blank line between documents."""
    return "\n\n".join(sources)


def load_items(split):
    items = []
    with open(ROOT / "data/benchmark_v1" / f"{split}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            r["source"] = join_sources(r["sources"])
            r["src_bin"] = bin_of(r["ref_tokens"]["sources"], SRC_BINS)
            r["sum_bin"] = bin_of(r["ref_tokens"]["summary"], SUM_BINS)
            items.append(r)
    return items


def method_view(item):
    """What a verifier may see: no gold label, no dataset metadata."""
    return {"id": item["id"], "source": item["source"], "sources": item["sources"],
            "query": item.get("query"), "summary": item["summary"]}


def smoke_subset(items, per_bin=3, longest=2):
    """Deterministic smoke set: `per_bin` items per source bin by id hash, plus the longest items."""
    key = lambda r: hashlib.sha1(r["id"].encode()).hexdigest()
    chosen = []
    for _, name in SRC_BINS:
        chosen += sorted((r for r in items if r["src_bin"] == name), key=key)[:per_bin]
    ids = {r["id"] for r in chosen}
    chosen += [r for r in sorted(items, key=lambda r: -r["ref_tokens"]["sources"]) if r["id"] not in ids][:longest]
    return chosen


class TokenCounter:
    """Counts forward calls and tokens per watched module via forward pre-hooks.

    `tokens` uses the attention mask when one is passed (non-padding tokens); `padded_tokens` is
    batch x length. Decoder steps of `generate` show up as calls with length 1.
    """

    def __init__(self):
        self.stats, self.handles = {}, []

    def watch(self, name, module):
        def hook(_, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            if ids is None and kwargs.get("inputs_embeds") is not None:
                ids = kwargs["inputs_embeds"][..., 0]
            if ids is None or not hasattr(ids, "shape"):
                return
            n = ids.shape[-1]  # leading dims (batch, multiple-choice options) are all sequences
            b = ids.numel() // n if n else 0
            mask = kwargs.get("attention_mask")
            real = int(mask.sum()) if mask is not None and tuple(mask.shape) == tuple(ids.shape) else b * n
            s = self.stats.setdefault(name, dict(calls=0, examples=0, tokens=0, padded_tokens=0))
            s["calls"] += 1
            s["examples"] += b
            s["tokens"] += real
            s["padded_tokens"] += b * n
        self.handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))

    def reset(self):
        self.stats = {}

    def totals(self):
        t = dict(calls=0, examples=0, tokens=0, padded_tokens=0)
        for s in self.stats.values():
            for k in t:
                t[k] += s[k]
        return t


def unique_parameters(modules):
    """Distinct parameter elements over all loaded modules (shared tensors counted once, buffers excluded)."""
    seen, total = set(), 0
    for m in modules:
        for p in m.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
    return total


def memory_snapshot():
    import psutil
    out = {"rss_bytes": psutil.Process().memory_info().rss,
           "maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    try:
        import torch
        if torch.cuda.is_available():
            out.update(gpu_alloc_bytes=torch.cuda.memory_allocated(),
                       gpu_peak_alloc_bytes=torch.cuda.max_memory_allocated(),
                       gpu_reserved_bytes=torch.cuda.memory_reserved(),
                       gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except ImportError:
        pass
    return out

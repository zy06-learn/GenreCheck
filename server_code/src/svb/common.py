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


# Paper-method assets prepared on 2026-10-13 (weights hash-verified, code at pinned commits).
METHODS_ROOT = ROOT / "methods_reproduction_20261013_v1"


def model_dir(repo, rev=None):
    """Local snapshot of an HF repo: models/prepared/<org>__<name>/<rev>/, else the 2026-10-13 asset root."""
    for base in (ROOT / "models/prepared", METHODS_ROOT / "models"):
        dirs = [d for d in glob.glob(str(base / repo.replace("/", "__") / (rev or "*"))) if os.path.isdir(d)]
        if len(dirs) > 1:
            raise ValueError(f"{repo}: expected exactly one revision under {base}, found {dirs}")
        if dirs:
            return dirs[0]
    raise ValueError(f"{repo}: no local snapshot")


def code_dir(name):
    old = ROOT / "code/methods" / name
    return str(old if old.exists() else METHODS_ROOT / "code" / name)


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


def load_input(path):
    """Prepared items from a jsonl file (e.g. the redundancy ladder); `level` becomes the timed-batch key."""
    items = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            r["source"] = join_sources(r["sources"])
            r["src_bin"] = r["level"]
            r["sum_bin"] = bin_of(r["ref_tokens"]["summary"], SUM_BINS)
            items.append(r)
    return items


TRACKS = ROOT / "data/annotation_tracks_v1_20261011"
GOLD = {"Supported": 1, "Unsupported": 0}  # pending / no-fact targets stay None: scored for cost, not quality


def load_track(track):
    """Annotation-track inputs. A: D + full S. B (sentence main protocol): D + the target sentence only; the
    full S, parent id and position stay in the data files and are not shown to the verifier.
    S (sentence mode of E1): B plus every summary-only (AggreFact) summary split into sentences with the same
    frozen punkt rule as the RAGTruth targets; those sentences have no gold (None) and only feed aggregation.
    Gold labels and cl100k token counts come from the index files (the inputs never carry them)."""
    if track == "S":
        return load_track("B") + summary_only_sentences()
    level, name = {"A": ("summary", "summary.jsonl"), "B": ("sentence", "sentence.jsonl")}[track]
    gold = {}
    with open(TRACKS / f"indexes/{level}_gold_and_strata.jsonl") as f:
        for line in f:
            g = json.loads(line)
            gold[g["id"]] = g
    items = []
    with open(TRACKS / "inputs" / name) as f:
        for line in f:
            r = json.loads(line)
            rid = r["target_id"] if track == "B" else r["parent_id"]
            g = gold[rid]
            text, n_text = (r["target_text"], g["target_tokens"]) if track == "B" else (r["summary"], g["S_tokens"])
            items.append(dict(id=rid, parent_id=r["parent_id"], dataset=r["dataset"], split=track,
                              sources=r["sources"], source=join_sources(r["sources"]), summary=text, query=None,
                              ref_tokens={"sources": g["D_tokens"], "summary": n_text},
                              faithful=GOLD.get(g["gold"]), src_bin=bin_of(g["D_tokens"], SRC_BINS),
                              sum_bin=bin_of(n_text, SUM_BINS)))
    return items


SUMMARY_ONLY = ("AggreFact",)  # datasets with summary labels only


def summary_only_sentences():
    """Sentence items for summary-only datasets: frozen punkt spans (the rule used for RAGTruth targets)."""
    import tiktoken
    from nltk.tokenize.punkt import PunktTokenizer
    enc, punkt = tiktoken.get_encoding("cl100k_base"), PunktTokenizer("english")
    out = []
    for r in load_track("A"):
        if r["dataset"] not in SUMMARY_ONLY:
            continue
        for i, (s, e) in enumerate(punkt.span_tokenize(r["summary"])):
            text = r["summary"][s:e]
            n = len(enc.encode(text))
            out.append(dict(r, id=f"{r['id']}::punkt:{i}", parent_id=r["id"], split="S", summary=text,
                            ref_tokens={"sources": r["ref_tokens"]["sources"], "summary": n},
                            faithful=None, sum_bin=bin_of(n, SUM_BINS)))
    return out


def stratified_sample(items, k):
    """Deterministic pilot subset: up to k items per (dataset, source bin), chosen by id hash."""
    key = lambda r: hashlib.sha1(r["id"].encode()).hexdigest()
    groups = {}
    for r in items:
        groups.setdefault((r["dataset"], r["src_bin"]), []).append(r)
    return [r for g in groups.values() for r in sorted(g, key=key)[:k]]


def parent_sample(items, n, track_a=None):
    """E2 subset: per dataset, n parent summaries stratified by (gold, source bin), round-robin over strata in
    sha1(id) order; keeps every item (whole summary or sentence) whose parent is chosen."""
    parents = track_a if track_a is not None else load_track("A")
    by_ds = {}
    for p in parents:
        by_ds.setdefault(p["dataset"], {}).setdefault((p["faithful"], p["src_bin"]), []).append(p)
    key = lambda r: hashlib.sha1(r["id"].encode()).hexdigest()
    chosen = set()
    for strata in by_ds.values():
        queues = [sorted(v, key=key) for _, v in sorted(strata.items(), key=lambda kv: str(kv[0]))]
        picked = 0
        while picked < n and any(queues):
            for q in queues:
                if q and picked < n:
                    chosen.add(q.pop(0)["id"])
                    picked += 1
    return [r for r in items if r.get("parent_id", r["id"]) in chosen]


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
            has_mask = mask is not None and tuple(mask.shape) == tuple(ids.shape)
            real = int(mask.sum()) if has_mask else b * n
            # sum of squared per-sequence lengths, for the attention term of analytic FLOPs
            sq = int((mask.reshape(-1, n).sum(-1).double() ** 2).sum()) if has_mask else b * n * n
            s = self.stats.setdefault(name, dict(calls=0, examples=0, tokens=0, padded_tokens=0,
                                                 sq_tokens=0, padded_sq_tokens=0))
            s["calls"] += 1
            s["examples"] += b
            s["tokens"] += real
            s["padded_tokens"] += b * n
            s["sq_tokens"] += sq
            s["padded_sq_tokens"] += b * n * n
        self.handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))

    def reset(self):
        self.stats = {}

    def totals(self):
        t = dict(calls=0, examples=0, tokens=0, padded_tokens=0, sq_tokens=0, padded_sq_tokens=0)
        for s in self.stats.values():
            for k in t:
                t[k] += s.get(k, 0)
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
